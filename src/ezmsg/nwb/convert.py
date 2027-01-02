"""Apply an NWB stream's scaling downstream, instead of at the reader.

:class:`~ezmsg.nwb.slicer.NWBSlicer` never applies a file's conversion -- it
hands back the stored integers and describes them, carrying the factors under
``nwb_scaling_*`` attrs (see :mod:`~ezmsg.nwb.scaling`). This is what picks them
up later in the graph, so a stage far from the file can do exactly what the
reader would have.

Why defer at all? Reading raw is the only way to keep a broadband stream int16
through the parts of a graph that do not care about units. Scaling at the reader
doubles every message to float32 immediately -- ~80 GB per recording-hour going
to ~160 -- and a graph that decimates, selects a channel subset, or windows
before it needs volts pays that on samples it is about to discard. Putting this
transformer after those stages converts what survives.

The other use is a graph whose source is not always a file: the reader emits
what the file declares, and one of these pinned to ``target_unit`` at the head
of the processing chain makes every branch downstream agree on a scale
regardless.

**Everything per-stream is resolved once.** A stream's scaling does not change
from message to message, so resolving overrides, parsing units, and building the
output ``attrs`` on every message is pure waste -- and at simulated-online sizes
(30 samples) that waste was 60% of the call. :class:`NWBScalingTransformer`
caches a :class:`_Plan` per stream key and does nothing per message but one
multiply.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

import ezmsg.core as ez
import numpy as np
from ezmsg.baseproc import BaseStatefulTransformer, BaseTransformerUnit, processor_state
from ezmsg.util.messages.axisarray import AxisArray, chain_config_id
from ezmsg.util.messages.util import replace

from .scaling import (
    DEFAULT_CONVERSION_DTYPE,
    GAIN_ATTR,
    SCALING_ATTRS,
    UNIT_ATTR,
    StreamScaling,
    VoltageUnit,
    coerce_voltage_unit,
    convert_to_target_unit,
    is_identity_scaling,
    is_voltage_stream,
    override_for,
    parse_voltage_unit,
    scaling_fingerprint,
    unit_ratio,
)


class NWBScalingSettings(ez.Settings):
    """Settings for :class:`NWBScalingTransformer`.

    Deliberately the same names and forms as the corresponding
    ``NWBIteratorSettings`` fields, so moving the work down the graph is a
    matter of moving the settings, not rewriting them.
    """

    conversion_dtype: str = DEFAULT_CONVERSION_DTYPE
    """Output dtype for a message that gets scaled (default ``float32``)."""
    scale_override: typing.Union[float, dict[str, float], None] = None
    """Replace the gain the message reports, for a file whose recorded factors
    are wrong. Bare value or ``{stream_key: value}``, matched against
    ``msg.key``."""
    unit_override: typing.Union[str, dict[str, str], None] = None
    """Replace the reported unit without changing the gain. Same form."""
    target_unit: typing.Union[str, VoltageUnit, dict[str, typing.Union[str, VoltageUnit]], None] = None
    """Deliver voltage streams in this unit. Same form. Unlike the other two this
    also applies to a message that was already scaled and carries only its
    ``unit``, since a prefix change on top of a known unit is well defined."""


def _scaling_from_unit(attrs: typing.Mapping[str, typing.Any]) -> typing.Optional[StreamScaling]:
    """Treat a message that declares only a ``unit`` as already-scaled.

    Once this transformer has run it strips the ``nwb_scaling_*`` keys and leaves
    ``unit`` behind, so a second one downstream has nothing else to go on. That is
    enough for the only operation still meaningful at that point: ``target_unit``
    is a prefix change on top of a known unit, which needs the unit and nothing
    else. The gain and offset it would have read are the *file's*, describing
    stored counts that no longer exist -- which is exactly why they are dropped.

    Returns None for a unit that is not a voltage, so a ``pixels`` stream is left
    alone rather than reinterpreted.
    """
    unit = attrs.get("unit")
    if not unit or not is_voltage_stream(str(unit), is_electrical=False):
        return None
    # gain/offset are the identity: the values are already in ``unit``, and a
    # retarget scales them from there. Nothing here claims to describe counts.
    return StreamScaling(gain=1.0, offset=0.0, unit=str(unit), applied=True, voltage=True)


def _promoted_axis(message: AxisArray) -> typing.Optional[str]:
    """The axis holding scaling that was moved off ``attrs``, or None.

    ``ezmsg-sigproc``'s ``Concat`` does this when its inputs disagree: each
    differing key becomes a field on the axis it concatenated along. A ``unit``
    field counts only when nothing in ``attrs`` already answers for the data,
    since a ``ch`` axis may have a column of that name for its own reasons.
    """
    keys = SCALING_ATTRS
    if GAIN_ATTR not in message.attrs and "unit" not in message.attrs:
        keys = (*SCALING_ATTRS, "unit")
    for name, axis in message.axes.items():
        fields = getattr(getattr(axis, "data", None), "dtype", None)
        if fields is not None and fields.names and name in message.dims and any(k in fields.names for k in keys):
            return name
    return None


def _source(message: AxisArray, axis: typing.Optional[str]) -> typing.Optional[tuple]:
    """A by-value summary of everything a plan for *message* is built from."""
    if axis is None:
        return scaling_fingerprint(message.attrs)
    in_attrs = scaling_fingerprint({**dict.fromkeys(SCALING_ATTRS), **message.attrs})
    # No fingerprint means the contents are unknown, which must not match anything.
    contents = message.axes[axis].fingerprint or object()
    return (*in_attrs, message.attrs.get("unit"), axis, tuple(message.dims), contents)


@dataclass
class _Plan:
    """Everything a stream needs, resolved once and reused per message.

    ``source`` is the :func:`_source` of the message this was built from -- a
    by-value summary, so a stage that rebuilds attrs
    without changing the scaling still hits, and a stream whose scaling genuinely
    changes mid-run rebuilds. None when the message reported no scaling.

    ``attrs_ref`` is the attrs dict itself, for the cheap per-message identity
    check in :meth:`NWBScalingTransformer._process`.
    """

    source: typing.Any
    attrs_ref: typing.Any
    out_attrs: dict[str, typing.Any]
    """The complete attrs for output messages, prebuilt and shared. Shared is
    safe for the same reason the slicer shares its template's: nothing mutates
    an attrs dict in flight."""
    passthrough: bool = False
    """Nothing to do -- either no scaling reported, or already in the unit
    asked for. The message is returned as-is, not copied."""
    identity: bool = False
    """The scaling is a no-op arithmetically but the message's labels still need
    updating: say so in attrs without copying int16 into float to do it."""
    gain: typing.Any = None
    """Pre-cast to the output dtype and pre-reshaped for broadcasting."""
    offset: typing.Any = None
    """None when zero, so the common case skips a whole pass over the data."""
    dtype: typing.Any = None
    n_ch: int = -1
    """Channel count a vector gain was built for; -1 for a scalar gain."""
    ndim: int = -1
    parts: typing.Any = None
    """What this stage does to a stream, chained onto the input ``config_id``."""
    in_id: int = 0
    out_id: int = 0
    """``config_id`` for outputs, derived once per ``in_id``; 0 for an undeclared input."""
    axis: typing.Optional[str] = None
    """The axis the scaling was read from, or None when it was all in attrs."""
    axis_ref: typing.Any = None
    """That axis itself, for the same identity check as ``attrs_ref``."""
    out_axis: typing.Any = None
    """Its replacement, without the spent scaling; None when nothing else was on it."""

    def out_axes(self, message: AxisArray) -> dict[str, typing.Any]:
        if self.axis is None:
            return message.axes
        axes = {**message.axes, self.axis: self.out_axis}
        if self.out_axis is None:
            del axes[self.axis]
        return axes


@processor_state
class NWBScalingState:
    # ``processor_state`` builds the dataclass with ``init=False``, so a
    # ``default_factory`` would never run; the repo's convention is a plain
    # ``None`` default assigned on first reset.
    plans: dict[str, _Plan] | None = None
    settings_ref: typing.Any = None


class NWBScalingTransformer(BaseStatefulTransformer[NWBScalingSettings, AxisArray, AxisArray, NWBScalingState]):
    """Apply the scaling a message reports, and update what it reports.

    Idempotent, and structurally so: applying a scaling *consumes* it. The
    output carries no ``nwb_scaling_*`` keys, so a second of these in a chain
    finds nothing pending and has nothing to double-apply. Never inferred from
    the dtype -- "does this look like integers?" is exactly the kind of guess
    that makes wrong units silent.

    What it emits is ``unit`` and nothing else from this module. ``gain`` and
    ``offset`` described stored counts, and the multiply consumed them; a filter
    or a decimation downstream makes them less true still, so carrying them
    would hand a later stage a factor that looks authoritative and reconstructs
    nothing. Re-digitizing is a genuine need, but it happens after
    transformations those numbers never saw and so takes its range and
    resolution from the caller.

    A message with no ``nwb_scaling_*`` attrs and no ``unit`` passes through
    untouched: it did not come from an NWB reader, and inventing a scaling for
    it would be worse than doing nothing. One that kept its ``unit`` is still
    retargetable -- see :func:`_scaling_from_unit`.

    Scaling that ``Concat`` moved onto an axis because its inputs disagreed is
    read from there, per element, and consumed from there. If the elements end up
    in different units, ``unit`` is a field on that axis instead of an attr.

    State is a plan per stream key, not a single current plan, because one
    reader publishes every stream on one output: with a single plan, two
    interleaved streams would evict each other on every message and the cache
    would cost more than it saved.
    """

    # The check hashes the layout whenever ``config_id`` differs from the last message's, which
    # with interleaved streams is nearly every message. Each plan already chains what it changes
    # onto ``config_id``; a test holds it to that instead.
    VERIFY_OUTPUT_CONFIG = False

    def _reset_state(self, message: AxisArray) -> None:
        plans = self._state.plans
        if plans is None or self._state.settings_ref is not self.settings:
            # First message, or settings replaced at runtime -- every existing
            # plan was resolved against the old ones.
            plans = self._state.plans = {}
            self._state.settings_ref = self.settings
        axis = _promoted_axis(message)
        source = _source(message, axis)
        plan = plans.get(message.key)
        if plan is not None and plan.source == source:
            # Same scaling, different attrs dict -- an upstream stage rebuilt it.
            plan.attrs_ref = message.attrs
        elif axis is None:
            plan = plans[message.key] = self._build_plan(message, source)
        else:
            plan = plans[message.key] = self._build_promoted_plan(message, source, axis)
        plan.axis_ref = message.axes[axis] if axis is not None else None

    def _build_plan(self, message: AxisArray, fingerprint: typing.Optional[tuple]) -> _Plan:
        resolved = self._resolve(message, message.attrs)
        if resolved is None:
            return _Plan(source=fingerprint, attrs_ref=message.attrs, out_attrs=message.attrs, passthrough=True)

        gain, offset, final = resolved
        # The scaling is spent: drop it and keep only what the data now is.
        #
        # ``gain`` and ``offset`` describe stored counts -> values. Once the
        # multiply has happened those counts are gone, and every later stage --
        # a filter, a decimation, a re-reference -- makes them less true still.
        # Carrying them would offer a downstream consumer a factor that looks
        # authoritative and reconstructs nothing. Re-digitizing is a real need,
        # but it happens after transformations these numbers never saw, so it
        # takes its range and resolution from the caller instead.
        #
        # ``unit`` is the exception, and the whole point: it describes the data
        # in hand rather than its history, and it is what a downstream
        # ``target_unit`` needs (see :func:`_scaling_from_unit`).
        out_attrs = {k: v for k, v in message.attrs.items() if k not in SCALING_ATTRS}
        out_attrs["unit"] = final.unit
        if is_identity_scaling(gain, offset):
            # Arithmetically a no-op: record the unit, keep the stored dtype.
            return _Plan(
                source=fingerprint,
                attrs_ref=message.attrs,
                out_attrs=out_attrs,
                identity=True,
                parts=("identity", final.unit),
            )

        out_dtype = np.dtype(self.settings.conversion_dtype)
        gain_arr = np.asarray(gain, dtype=out_dtype)
        n_ch = -1
        if gain_arr.ndim == 1:
            n_ch = gain_arr.size
            _check_channels(gain_arr.size, message.data.shape, message.key)
            gain_arr = gain_arr.reshape((1, gain_arr.size) + (1,) * (message.data.ndim - 2))
        return _Plan(
            source=fingerprint,
            attrs_ref=message.attrs,
            out_attrs=out_attrs,
            gain=gain_arr,
            offset=out_dtype.type(offset) if offset else None,
            dtype=out_dtype,
            n_ch=n_ch,
            ndim=message.data.ndim,
            parts=("scaled", final.unit, gain, offset, out_dtype.str),
        )

    def _build_promoted_plan(self, message: AxisArray, source: tuple, axis: str) -> _Plan:
        """Resolve each element of *axis* as if it were a stream of its own."""
        if isinstance(message.attrs.get(GAIN_ATTR), np.ndarray):
            raise ValueError(
                f"{message.key!r} has a per-channel gain in attrs and more scaling on its {axis!r} axis, so the "
                f"two cannot be matched up. Apply the conversion before the streams are concatenated."
            )
        ax = message.axes[axis]
        names = ax.data.dtype.names
        fields = [k for k in (*SCALING_ATTRS, "unit") if k in names]
        gains, offsets, units = [], [], []
        passthrough = True
        for row in ax.data[fields].tolist():
            attrs = {**message.attrs, **dict(zip(fields, row))}
            resolved = self._resolve(message, attrs)
            if resolved is None:
                gain, offset, unit = 1.0, 0.0, str(attrs.get(UNIT_ATTR, attrs.get("unit", "")))
            else:
                passthrough = False
                gain, offset, unit = resolved[0], resolved[1], resolved[2].unit
            gains.append(gain)
            offsets.append(offset)
            units.append(unit)
        if passthrough:
            return _Plan(source=source, attrs_ref=message.attrs, out_attrs=message.attrs, passthrough=True, axis=axis)

        gain_arr, offset_arr = np.array(gains), np.array(offsets)
        # Concat fills in NaN, or 0 when it merges axes, for an input that had no gain to give.
        missing = np.flatnonzero(~np.isfinite(gain_arr) | (gain_arr == 0) | ~np.isfinite(offset_arr))
        if missing.size:
            raise ValueError(
                f"{missing.size} of {len(gains)} elements on the {axis!r} axis of {message.key!r} report no gain or "
                f"offset (first: {missing[0]}), while others do. Apply the conversion to each stream before "
                f"concatenating them."
            )

        if len(set(units)) > 1:
            # Two spellings of one unit are not a disagreement.
            units = [getattr(parse_voltage_unit(u), "value", u) for u in units]
        mixed = len(set(units)) > 1
        out_attrs = {k: v for k, v in message.attrs.items() if k not in SCALING_ATTRS and k != "unit"}
        columns = {n: ax.data[n] for n in names if n not in fields}
        if mixed:
            columns["unit"] = np.array(units)
        else:
            out_attrs["unit"] = units[0]
        out_axis = None
        if columns:
            data = np.empty(len(units), dtype=[(n, c.dtype, c.shape[1:]) for n, c in columns.items()])
            for n, c in columns.items():
                data[n] = c
            out_axis = replace(ax, data=data)

        plan = _Plan(source=source, attrs_ref=message.attrs, out_attrs=out_attrs, axis=axis, out_axis=out_axis)
        if not offset_arr.any() and is_identity_scaling(gain_arr, 0.0):
            plan.identity = True
            plan.parts = ("identity", tuple(units))
            return plan
        plan.dtype = np.dtype(self.settings.conversion_dtype)
        shape = [1] * message.data.ndim
        shape[message.dims.index(axis)] = len(units)
        plan.gain = gain_arr.astype(plan.dtype).reshape(shape)
        plan.offset = offset_arr.astype(plan.dtype).reshape(shape) if offset_arr.any() else None
        plan.parts = ("scaled", tuple(units), gain_arr, offset_arr, plan.dtype.str)
        return plan

    def _resolve(
        self, message: AxisArray, attrs: typing.Mapping[str, typing.Any]
    ) -> typing.Optional[tuple[typing.Any, float, StreamScaling]]:
        """The gain and offset to apply for what *attrs* report, and the result.

        None when there is nothing to do: no scaling reported, or already in the
        unit asked for.
        """
        scaling = StreamScaling.from_attrs(attrs) or _scaling_from_unit(attrs)
        if scaling is None:
            return None
        requested = override_for(self.settings.target_unit, message.key)
        target = coerce_voltage_unit(requested) if requested is not None and scaling.voltage else None
        if scaling.applied:
            return self._plan_retarget(message, scaling, target)
        return self._plan_apply(message, scaling, target)

    def _plan_retarget(
        self, message: AxisArray, scaling: StreamScaling, target: typing.Optional[VoltageUnit]
    ) -> typing.Optional[tuple[typing.Any, float, StreamScaling]]:
        """Data already carries its gain and offset; only a unit change is left.

        And that is one multiply: for ``value = stored * gain + offset``, scaling
        the values by the unit ratio carries the offset along with them, so
        there is nothing to unwind.
        """
        for name, value in (
            ("scale_override", self.settings.scale_override),
            ("unit_override", self.settings.unit_override),
        ):
            if override_for(value, message.key) is not None:
                # Correcting a gain that was already applied would mean dividing
                # it back out -- an extra pass over the data and float error
                # accumulated to fix something the reader was better placed to
                # fix. Say so rather than half-doing it.
                raise ValueError(
                    f"{name} cannot be applied to {message.key!r}: its scaling was already applied upstream, "
                    f"and the factors it was applied with are gone. Move this transformer (or set {name} on "
                    f"it) ahead of whatever already converted the stream."
                )
        if target is None:
            return None
        ratio = unit_ratio(scaling.unit, target, stream_key=message.key)
        if ratio == 1.0:
            return None
        return (
            ratio,
            0.0,
            StreamScaling(scaling.gain * ratio, scaling.offset * ratio, target.value, True, scaling.voltage),
        )

    def _plan_apply(
        self, message: AxisArray, scaling: StreamScaling, target: typing.Optional[VoltageUnit]
    ) -> tuple[typing.Any, float, StreamScaling]:
        """Apply a pending scaling to stored samples, as the reader would have."""
        gain, offset, unit = scaling.gain, scaling.offset, scaling.unit
        override = override_for(self.settings.scale_override, message.key)
        if override is not None:
            gain = override
        forced = override_for(self.settings.unit_override, message.key)
        if forced is not None:
            unit = str(forced)
        if target is not None:
            gain, offset, unit = convert_to_target_unit(gain, offset, unit, target, stream_key=message.key)
        return gain, offset, StreamScaling(gain, offset, unit, True, scaling.voltage)

    def _process(self, message: AxisArray) -> AxisArray:
        plan = self._state.plans.get(message.key)
        if (
            plan is None
            or plan.attrs_ref is not message.attrs
            or (plan.axis is not None and message.axes.get(plan.axis) is not plan.axis_ref)
        ):
            # Not hashed while config_id is unchanged, and config_id may leave attrs (the scaling) out.
            self._reset_state(message)
            plan = self._state.plans[message.key]
        if plan.passthrough:
            return message
        if plan.in_id != message.config_id:
            plan.in_id = message.config_id
            plan.out_id = message.config_id and chain_config_id(message.config_id, plan.parts)
        if plan.identity:
            return replace(message, axes=plan.out_axes(message), attrs=plan.out_attrs, config_id=plan.out_id)
        data = message.data
        if plan.n_ch >= 0 and (data.ndim != plan.ndim or data.shape[1] != plan.n_ch):
            # Re-checked per message, not just per plan: the plan is keyed on the
            # reported scaling, which an upstream channel selection does not
            # change even though it invalidates a positional gain.
            _check_channels(plan.n_ch, data.shape, message.key)
        out = np.multiply(data, plan.gain, dtype=plan.dtype)
        if plan.offset is not None:
            out += plan.offset
        return replace(message, data=out, axes=plan.out_axes(message), attrs=plan.out_attrs, config_id=plan.out_id)


def _check_channels(n_gain: int, shape: tuple[int, ...], stream_key: str) -> None:
    """A per-channel gain is positional, so a stage that dropped or reordered
    channels upstream has silently invalidated it. Length is the only check
    available, and it catches the common case (a channel subset)."""
    if len(shape) < 2 or n_gain != shape[1]:
        raise ValueError(
            f"per-channel gain of length {n_gain} does not fit {stream_key!r} with shape {shape}. "
            f"A stage upstream changed the channel axis after the scaling was recorded; apply the conversion "
            f"before that stage, or at the reader."
        )


class NWBScalingUnit(BaseTransformerUnit[NWBScalingSettings, AxisArray, AxisArray, NWBScalingTransformer]):
    SETTINGS = NWBScalingSettings
