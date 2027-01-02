"""NWBSlicer: Shared NWB file handling for iterators and clock-driven producers."""

from __future__ import annotations

import datetime
import functools
import math
import os
import time
import typing
from dataclasses import dataclass
from pathlib import Path

import ezmsg.core as ez
import h5py
import numpy as np
import pynwb
import remfile
from ezmsg.util.messages.axisarray import AxisArray, chain_config_id, compute_config_id
from ezmsg.util.messages.util import replace

from .clockmodel import (
    DEFAULT_DEJITTER_KNOTS,
    DEFAULT_DEJITTER_METHOD,
    GAP_MIN_S,
    GAP_VERIFY_WIN,
    ClockModel,
    ClockTimes,
    cache_lookup,
    cache_store,
    detect_group_gaps,
    find_real_gaps,
    gap_threshold,
    group_clocks,
    group_models,
)
from .electrodes import _column_values, build_channel_axis, series_channel_axis
from .scaling import StreamScaling, describe_stream_scaling, scaling_fingerprint
from .util import ReferenceClockType, as_text, as_text_array, interval_median, is_zarr_array

# Default gap threshold as a fraction of the nominal sample period (1.5x period).
# Sits between neural-data jitter (<~1.05x) and the smallest real gap (one dropped
# sample = ~2x), so it catches every gap without splitting on jitter. Shared as the
# default for the slicer, iterator, and clock-driven producer.
DEFAULT_GAP_TOL = 0.5

# Interval window for the nominal-rate estimate, as a fraction of the median
# interval. Intervals outside it are gaps, backward clock steps, or the forward
# excursion that pairs with one -- none of which describe the sample period.
RATE_TRIM_LO = 0.5
RATE_TRIM_HI = 1.5


def infer_nominal_rate(dts: np.ndarray) -> float:
    """Sample rate from per-sample intervals: the mean of the non-outlier ones.

    Deliberately **not** ``1 / median(dt)``, which is biased whenever the
    timestamps are quantised more coarsely than the jitter they carry. The
    median snaps to whichever grid point holds the most intervals; the true
    period generally falls *between* two grid points, so the estimate lands on
    one of them and stays there no matter how many samples are averaged. On real
    30 kHz recordings whose stamps step in 4e-8 s, intervals split between
    3.332e-5 and 3.336e-5 and the median reports 30012.005 Hz for a stream
    delivering 30000.104 -- 0.04%, which is ~0.8 ms of misplacement by the end of
    a 2 s chunk. The mean averages across the grid and recovers the true period.

    The trim is what makes the mean usable: a raw mean is dragged by real gaps
    (one 10 ms hole in the example above pulls the estimate to 29970 Hz). Keeping
    only intervals within ``[RATE_TRIM_LO, RATE_TRIM_HI] * median`` drops gaps,
    backward steps from clock sync, and the forward excursions that pair with
    them, leaving the intervals that actually describe the sample period.

    Returns 0.0 for input from which no rate can be estimated; callers treat 0.0
    as "irregular, use a CoordinateAxis".
    """
    if dts.size == 0:
        return 0.0
    median = interval_median(dts)
    if not np.isfinite(median) or median <= 0.0:
        return 0.0
    core = dts[(dts > RATE_TRIM_LO * median) & (dts < RATE_TRIM_HI * median)]
    # Empty core means the intervals are not clustered around their own median
    # (bimodal, or mostly outliers). Nothing better to say than the median.
    period = float(core.mean()) if core.size else median
    return 1.0 / period if period > 0.0 else 0.0


def nominal_rate(series: pynwb.TimeSeries, times: typing.Any) -> float:
    """A timestamped series' sample rate: the one stored with it, else inferred from *times*.

    *times* is any run of its timestamps, read only when needed. 0.0 for a series with no
    regular rate, such as markers.
    """
    if series.rate is not None:
        return series.rate
    if "rate" in series.timestamps.attrs:
        return series.timestamps.attrs["rate"]
    dts = np.diff(times[:])
    if dts.size == 0:
        return 0.0
    variance = float(np.var(dts))
    # ``np.var`` twice was two full passes to evaluate one ``or``; the second only ran
    # when the first failed, but it ran on every irregular stream, which is the slow case.
    if variance < 1e-3 or variance < 0.05 * interval_median(dts):
        return infer_nominal_rate(dts)
    return 0.0


def find_gaps(timestamps: np.ndarray, gain: float, gap_tol: float) -> np.ndarray:
    """Indices ``i`` where a gap separates sample ``i`` from sample ``i + 1``.

    A gap is an inter-sample interval exceeding ``(1 + gap_tol) * gain`` — i.e.
    the timestamps jump by more than ``(1 + gap_tol)`` nominal sample periods.
    Returns the left-edge indices as an ``int`` array (empty when there are
    fewer than two samples, no usable ``gain``, or no gaps). Shared by the
    iterator (which splits chunks at gaps) and the slicer's ``read_by_time``
    (which switches to a CoordinateAxis when a window spans one).
    """
    if gain <= 0.0 or timestamps.shape[0] < 2:
        return np.empty(0, dtype=int)
    return np.flatnonzero(np.diff(timestamps) > gain * (1.0 + gap_tol))


def is_zarr_store(filepath: typing.Union[os.PathLike, str]) -> bool:
    """An NWB file stored as an hdmf-zarr store: a ``.zarr`` path (local or URL), or a local
    directory holding a Zarr root."""
    p = str(filepath).split("?")[0].rstrip("/")
    return p.endswith(".zarr") or (Path(p).is_dir() and any((Path(p) / n).exists() for n in ("zarr.json", ".zgroup")))


@dataclass
class StreamInfo:
    """Per-stream metadata discovered from an NWB file."""

    dset: typing.Any
    """h5py dataset or numpy array containing the data."""

    template: AxisArray
    """AxisArray with zero-length time dim, used as a template for output messages."""

    fs: float = 0.0
    """Nominal sample rate (0 for events/irregular)."""

    t0: float = 0.0
    """Starting time (relative to file, before ts_off adjustment)."""

    n_samples: int = 0
    """Total sample count in the stream."""

    timestamps: typing.Any = None
    """h5py dataset, numpy array or :class:`~ezmsg.nwb.clockmodel.ClockTimes` of explicit
    timestamps, or None for rate-only. Only slices and single indices work on all three."""

    has_timestamps: bool = False
    """Whether the file has explicit per-sample timestamps for this stream."""

    is_event: bool = False
    """Whether this stream is a table of intervals or events, or annotations, vs timeseries."""

    t_stop: typing.Optional[float] = None
    """When the last event ends (relative to file, before ts_off adjustment), for a table
    that says so. None means the stream ends with its last timestamp or sample."""

    gap_times: typing.Any = None
    """Per-sample timestamps to look for gaps in, when they are more reliable than
    ``timestamps``: the paired ``*_device_ts`` series' own timestamps."""

    gaps: typing.Optional[np.ndarray] = None
    """Left-edge sample indices of this stream's gaps, when the dejitter pass has
    already found them all. None means look chunk by chunk
    (see :meth:`NWBSlicer.segment_starts`)."""

    skipped: typing.Optional[np.ndarray] = None
    """``[start, stop)`` sample indices inside ``invalid_times``, one row per run, in order.
    None when nothing is skipped (see :meth:`NWBSlicer.runs`)."""

    table_ref: typing.Any = None
    """Reference to the interval or events table, for a stream that comes from one."""

    scaling: typing.Optional[StreamScaling] = None
    """What this stream's stored samples mean -- gain, offset, and the unit they
    would be in once those are applied.

    The file's own numbers verbatim, including its unit string, which is
    frequently wrong; interpreting it here would hide that. Correcting and
    applying it is :mod:`~ezmsg.nwb.convert`'s job. Copied onto every message's
    ``nwb_scaling_*`` attrs. None only for text streams, which have no scaling
    to describe.
    """

    @property
    def n_to_send(self) -> int:
        """Where the samples to send end: ``n_samples``, less a skipped span that runs to the end."""
        if self.skipped is not None and self.skipped[-1, 1] == self.n_samples:
            return int(self.skipped[-1, 0])
        return self.n_samples


def _extract_timeseries_from_container(container, address: str | None = None) -> list[tuple[str, pynwb.TimeSeries]]:
    """Recursively extract all TimeSeries objects from a container."""
    if address is None:
        address = container.name
    timeseries = []
    for obj in container.children:
        joint_address = f"{address}/{obj.name}"
        if isinstance(obj, pynwb.TimeSeries):
            timeseries.append((joint_address, obj))
        elif hasattr(obj, "children") and len(obj.children) > 0:
            timeseries.extend(_extract_timeseries_from_container(obj, joint_address))
    return timeseries


def _is_bytes_text(dset: typing.Any) -> bool:
    """True when this dataset's values arrive as ``bytes`` rather than ``str``.

    Covers both shapes the character-set problem takes: a fixed-length column
    (dtype ``S``) and a variable-length one declared ASCII, which h5py hands
    back as an object array of ``bytes``. See :func:`~.util.as_text`.
    """
    dtype = getattr(dset, "dtype", None)
    if dtype is None:
        return False
    if dtype.kind == "S":
        return True
    if dtype.kind != "O" or 0 in dset.shape:
        return False
    return isinstance(dset[(0,) * dset.ndim], bytes)


def _electrode_group_manufacturer(child: pynwb.TimeSeries) -> str:
    """Return the manufacturer of the Device backing this TimeSeries.

    Only meaningful for ElectricalSeries / FeatureExtraction-style containers
    whose ``electrodes`` DynamicTableRegion links back to an ElectrodeGroup →
    Device. Returns ``""`` when the link is absent, unreadable, or the
    Device's ``manufacturer`` attribute is unset/"unknown".
    """
    try:
        electrodes = getattr(child, "electrodes", None)
        if electrodes is None:
            return ""
        # ``electrodes`` is a DynamicTableRegion; .table → ElectrodesTable.
        table = getattr(electrodes, "table", None)
        if table is None:
            return ""
        # Grab any electrode row's group (they all share the device for an
        # ElectricalSeries with a single ElectrodeGroup).
        group_col = table["group"]
        if len(group_col) == 0:
            return ""
        group = group_col[0]
        device = getattr(group, "device", None)
        if device is None:
            return ""
        # ``as_text``, not ``str``: this value becomes a prefix to match on, and
        # a bytes repr ("b'CereLink'") matches nothing, so every stream the
        # caller named by bare device would be skipped in silence. hdmf happens
        # to decode ASCII *attributes* on the way out even though it leaves
        # datasets alone -- so this is a guard against that asymmetry changing,
        # not a live bug.
        manufacturer = as_text(getattr(device, "manufacturer", "") or "")
        if manufacturer.lower() == "unknown":
            return ""
        return manufacturer
    except (AttributeError, KeyError, IndexError, TypeError):
        return ""


def _match_stream_key(child: pynwb.TimeSeries, stream_keys: list[str] | None) -> str | None:
    """Resolve the user-facing key for a TimeSeries given the *stream_keys* filter.

    Returns:
    * ``child.name`` if *stream_keys* is None (no filter — keep the literal
      NWB container name).
    * ``child.name`` if it appears in *stream_keys* (exact match).
    * The bare ``<key>`` portion if ``child.name == f"{manufacturer}_{key}"``
      for some ``<key>`` in *stream_keys* and the linked Device's
      ``manufacturer`` attribute equals ``<manufacturer>``. This keeps
      configs that name the bare device (e.g. ``["NPLAY"]``) working when
      the NWB writer prefixes containers with the manufacturer (e.g.
      ``"CereLink_NPLAY"``). The returned ``<key>`` is then used as the
      stream's storage key and template ``.key``, so downstream consumers
      see the name they asked for.
    * ``None`` when nothing matches and the stream should be skipped.
    """
    if stream_keys is None:
        return child.name
    if child.name in stream_keys:
        return child.name
    manufacturer = _electrode_group_manufacturer(child)
    if not manufacturer:
        return None
    prefix = f"{manufacturer}_"
    if not child.name.startswith(prefix):
        return None
    stripped = child.name[len(prefix) :]
    if stripped in stream_keys:
        return stripped
    return None


class NWBSlicer:
    """Shared NWB file handling: open, discover streams, and slice data.

    Args:
        filepath: Path to NWB file (local or remote URL).
        reference_clock: Which reference clock to use for timestamps.
        reref_now: If True, re-reference timestamps to the current time.
        stream_keys: Optional filter for which streams to discover.
        rdcc_nbytes: HDF5 raw data chunk cache size in bytes. Larger values reduce
            re-decoding when consecutive reads cross HDF5 chunk boundaries.
        rdcc_nslots: HDF5 raw data chunk cache slot count. Should be a prime number
            roughly 10x the number of chunks expected to be hot at once.
        dejitter: When True (default), reconstruct smoothed, strictly-monotone
            timestamps for continuous streams that carry a paired ``*_device_ts``
            sibling (the structural mark of a re-timestamped fixed-rate
            acquisition). This collapses the per-sample clock jitter that would
            otherwise shatter such a stream into thousands of gap-split chunks.
            Streams that share a device clock (PTP-synchronised hubs) are
            detected automatically and the cleanest one supplies the clock model
            for the rest; see :mod:`~ezmsg.nwb.clockmodel`. Set False to read raw
            timestamps unchanged.
        clock_groups: Override auto clock-group detection. ``None`` auto-detects;
            a list of key-lists forces exactly those groupings (unlisted
            correctable streams become singleton self-fits). Ignored when
            ``dejitter`` is False.
        dejitter_cache: Cache the fitted clock models on disk (default
            True) so repeated opens of the same file -- e.g. multi-pass training
            -- fit once and reload thereafter.
        real_gap_threshold: Guard against smoothing over *genuine* data gaps
            (dropped packets). ``None`` (default) auto-derives a per-stream jump
            threshold from that stream's jitter envelope, so only jumps
            unambiguously above jitter are treated as real gaps; a float sets an
            explicit threshold in seconds. Real gaps are preserved (each inter-gap
            segment is reconstructed independently) so the iterator still splits a
            chunk there. Pass ``float("inf")`` to disable the guard and smooth
            everything. Also overrides the threshold :meth:`segment_starts` uses.
        gap_tolerance: The smallest margin, in seconds, above one sample period
            that an interval must exceed to count as a gap. See
            :meth:`segment_starts` for the whole rule.
        structured_ch_axis: Build the ``ch`` axis as a structured
            :data:`~ezmsg.nwb.electrodes.CHANNEL_DTYPE` array -- position,
            label, bank, headstage, array identity -- from the electrodes table,
            matching what a live acquisition source emits, so a graph replaying
            a file sees the axis it was written against. Default False: the
            columns this reads are an acquisition-stack convention rather than
            part of the NWB schema, and most files carry none of them. Raises
            for a file that has none rather than inventing geometry. Any further
            electrodes column follows those fields under its own name. A series
            without electrodes takes its fields from a ``<name>_channels`` table
            beside it, one field per column. See :mod:`~ezmsg.nwb.electrodes`.
        skip_invalid_times: Leave samples inside the file's ``invalid_times`` out of
            :meth:`runs`, which the readers go by. A row that references series
            applies to those alone, any other row to every series. Event streams
            keep all their events. :meth:`read_by_index` and :meth:`read_by_time`
            still read whatever they are asked for.
        min_invalid_duration: Ignore invalid spans shorter than this, in seconds.
            Spans that touch or overlap count as one.
    Note:
        Data comes back as the file stores it -- integer ADC counts, typically,
        not the unit the file declares. Every message carries what it takes to
        convert under its ``nwb_scaling_*`` attrs; put a
        :class:`~ezmsg.nwb.convert.NWBScalingUnit` in the graph (or call
        :class:`~ezmsg.nwb.convert.NWBScalingTransformer` directly) to apply it.
        Doing it there rather than here is both cleaner and marginally faster --
        see :mod:`~ezmsg.nwb.scaling`.
    """

    disk_cache = remfile.DiskCache(str(Path("~").expanduser() / ".ezmsg" / "nwb-cache"))

    DEFAULT_RDCC_NBYTES: typing.ClassVar[int] = 64 * 1024 * 1024
    DEFAULT_RDCC_NSLOTS: typing.ClassVar[int] = 10007

    def __init__(
        self,
        filepath: typing.Union[os.PathLike, str],
        reference_clock: ReferenceClockType = ReferenceClockType.SYSTEM,
        reref_now: bool = False,
        stream_keys: typing.Optional[list[str]] = None,
        rdcc_nbytes: int = DEFAULT_RDCC_NBYTES,
        rdcc_nslots: int = DEFAULT_RDCC_NSLOTS,
        dejitter: bool = True,
        clock_groups: typing.Optional[list[list[str]]] = None,
        dejitter_cache: bool = True,
        real_gap_threshold: typing.Optional[float] = None,
        structured_ch_axis: bool = False,
        storage_options: typing.Optional[dict] = None,
        gap_tolerance: float = GAP_MIN_S,
        skip_invalid_times: bool = False,
        min_invalid_duration: float = 0.0,
    ):
        self._filepath = filepath
        self._storage_options = storage_options
        self._reference_clock = reference_clock
        self._reref_now = reref_now
        self._stream_keys = stream_keys
        self._rdcc_nbytes = rdcc_nbytes
        self._rdcc_nslots = rdcc_nslots
        self._dejitter = dejitter
        self._clock_groups = clock_groups
        self._dejitter_cache = dejitter_cache
        self._real_gap_threshold = real_gap_threshold
        self._gap_tolerance = gap_tolerance
        self._structured_ch_axis = structured_ch_axis
        self._skip_invalid_times = skip_invalid_times
        self._min_invalid_duration = min_invalid_duration

        self._io: typing.Any = None  # NWBHDF5IO, or NWBZarrIO for a Zarr store
        self._ts_off: float = 0.0
        self._streams: dict[str, StreamInfo] = {}
        self._start_time: float = np.inf
        self._stop_time: float = -np.inf

        self._load()

    def _load(self) -> None:
        """Open the NWB file and discover all streams."""
        if is_zarr_store(self._filepath):
            from hdmf_zarr.nwb import NWBZarrIO  # the `zarr` extra

            self._io = NWBZarrIO(str(self._filepath), mode="r", storage_options=self._storage_options)
        elif str(self._filepath).startswith("http"):
            f = remfile.File(self._filepath, disk_cache=self.disk_cache)
            file = h5py.File(f, rdcc_nbytes=self._rdcc_nbytes, rdcc_nslots=self._rdcc_nslots)
            self._io = pynwb.NWBHDF5IO(file=file)
        else:
            file = h5py.File(self._filepath, "r", rdcc_nbytes=self._rdcc_nbytes, rdcc_nslots=self._rdcc_nslots)
            self._io = pynwb.NWBHDF5IO(file=file)
        nwbfile = self._io.read()

        # Compute timestamp offset
        if self._reref_now:
            if self._reference_clock == ReferenceClockType.SYSTEM:
                self._ts_off = time.time()
            elif self._reference_clock == ReferenceClockType.MONOTONIC:
                self._ts_off = time.monotonic()
            else:
                raise ValueError("Cannot re-reference to unknown clock.")
        else:
            if self._reference_clock in [ReferenceClockType.SYSTEM, ReferenceClockType.MONOTONIC]:
                local_dt = nwbfile.session_start_time.replace(tzinfo=datetime.timezone.utc).astimezone(tz=None)
                self._ts_off = local_dt.timestamp()
                if self._reference_clock == ReferenceClockType.MONOTONIC:
                    self._ts_off += time.monotonic() - time.time()
            else:  # UNKNOWN
                self._ts_off = 0.0

        start_time = np.inf
        stop_time = -np.inf

        # Discover interval tables (trials, epochs, custom intervals)
        time_intervals = getattr(nwbfile, "intervals", None)
        if time_intervals is not None:
            for attr, table in time_intervals.items():
                if table is not None and (self._stream_keys is None or attr in self._stream_keys):
                    start_time = min(start_time, self._ts_off + table.start_time[0])
                    stop_time = max(stop_time, self._ts_off + table.stop_time[-1])
                    # A table of bare intervals, as ``invalid_times`` often is, still needs a payload.
                    ch_labels = list(set(table.colnames) - {"start_time", "stop_time"}) or ["stop_time"]
                    # ``as_text_array``, not ``map(str, ...)``: an ASCII-declared
                    # column reads back as ``bytes``, and stringifying those gives
                    # the repr -- an event payload of "b'{\"cause\": ...}'" that no
                    # consumer can match or parse, with nothing raised to say so.
                    dset = np.array([as_text_array(table[_].data) for _ in ch_labels]).T
                    event_ch_ax = AxisArray.CoordinateAxis(data=np.array(ch_labels), dims=["ch"])
                    event_ch_ax.fingerprint  # primed once for the file -- see `_load` below
                    self._streams[attr] = StreamInfo(
                        dset=dset,
                        template=AxisArray(
                            data=np.zeros((0, len(ch_labels)), dtype=dset.dtype),
                            dims=["time", "ch"],
                            axes={
                                "time": AxisArray.CoordinateAxis(data=np.array([]), dims=["time"], unit="s"),
                                "ch": event_ch_ax,
                            },
                            key=attr,
                            stream_dim="time",
                        ),
                        fs=0.0,
                        t0=float(table.start_time[0]),
                        n_samples=len(table.start_time[:]),
                        timestamps=table.start_time[:],
                        has_timestamps=True,
                        is_event=True,
                        t_stop=float(table.stop_time[-1]),
                        table_ref=table,
                    )

        # Discover timeseries
        all_timeseries = _extract_timeseries_from_container(nwbfile)
        for module_name, module in nwbfile.processing.items():
            all_timeseries.extend(_extract_timeseries_from_container(module, address=f"root/{module_name}"))
        # Dedupe by NWB hierarchy address while preserving discovery order.
        # ``set(all_timeseries)`` works but its iteration order depends on
        # object hashes (which differ between file opens), so it produced
        # a different stream order on every NWBSlicer instance — surprising
        # for any code that compares messages from two iterators.
        seen_addresses: set[str] = set()
        deduped: list[tuple[str, pynwb.TimeSeries]] = []
        for addr, ts in all_timeseries:
            if addr in seen_addresses:
                continue
            seen_addresses.add(addr)
            deduped.append((addr, ts))
        all_timeseries = deduped
        self._all_timeseries = [ts for _, ts in all_timeseries]
        self._all_intervals = list((time_intervals or {}).values())
        self._all_events = list(nwbfile.events.values())

        # Names repeat across groups -- a table in ``/events`` and an older ``AnnotationSeries`` in
        # ``/acquisition``. The other stream keeps the bare name, which is what finds it today.
        taken = set(time_intervals or {}) | {ts.name for ts in self._all_timeseries}
        for table in self._all_events:
            key = f"events/{table.name}" if table.name in taken else table.name
            if self._stream_keys is not None and key not in self._stream_keys:
                continue
            if len(table) == 0:
                ez.logger.warning(f"Skipping empty EventsTable: {table.name}")
                continue
            info = self._streams[key] = self._events_info(key, table)
            start_time = min(start_time, self._ts_off + info.t0)
            stop_time = max(stop_time, self._ts_off + info.t_stop)

        # When a stream_keys filter is set and dejitter is on, also admit each
        # requested stream's ``*_device_ts`` partner into discovery even though
        # the user didn't list it: the dejitter pass needs the device timebase.
        # These partners are pruned from the public stream set after
        # reconstruction (see ``_apply_dejitter``), so they never surface as
        # iterable streams -- the filter behaves as requested while dejitter
        # still fires. Without a filter (None) every stream is already present.
        # Keyed by the partner's own name and giving the key it is stored under,
        # which follows the requested stream's: a stream asked for by its short
        # name (``HUB1`` for ``CereLink_HUB1``) has a partner that cannot be
        # matched by name, having no electrode group to take a manufacturer from.
        partner_keys: dict[str, str] = {}
        if self._dejitter and self._stream_keys is not None:
            for _, ts in all_timeseries:
                if isinstance(ts, pynwb.TimeSeries):
                    key = _match_stream_key(ts, self._stream_keys)
                    if key is not None:
                        partner_keys[f"{ts.name}_device_ts"] = f"{key}_device_ts"

        # Gaps are looked for on device time wherever a stream has it, dejittered or
        # not, so find each partner's timestamps here rather than through discovery
        # (which would read them in full to infer a rate they do not carry).
        device_ts = {
            ts.name: ts.timestamps
            for _, ts in all_timeseries
            if isinstance(ts, pynwb.TimeSeries) and ts.name.endswith("_device_ts") and ts.timestamps is not None
        }

        series: dict[str, pynwb.TimeSeries] = {}
        for address, child in all_timeseries:
            if type(child) is pynwb.misc.Units:
                ez.logger.warning("Units found in NWB file. Not yet supported.")
                continue
            if not isinstance(child, pynwb.TimeSeries):
                continue
            matched_key = _match_stream_key(child, self._stream_keys) or partner_keys.get(child.name)
            if matched_key is None:
                continue
            if child.data.size == 0:
                ez.logger.warning(f"Skipping empty TimeSeries: {child.name} {type(child)}")
                continue

            has_timestamps = hasattr(child, "timestamps") and child.timestamps is not None

            # ``AnnotationSeries`` is a ``TimeSeries`` by inheritance but an event
            # stream by intent: sparse, irregular, one text payload per row. Say so
            # explicitly.
            is_event_series = isinstance(child, pynwb.misc.AnnotationSeries)

            if has_timestamps:
                rate = (
                    0.0
                    if is_event_series
                    else nominal_rate(
                        child,
                        # A partner nobody asked for is here for the dejitter pass, which does not use its rate.
                        child.timestamps[:1024]
                        if matched_key not in (self._stream_keys or [matched_key])
                        else child.timestamps,
                    )
                )

                t0_val = child.timestamps[0]
                start_time = min(start_time, self._ts_off + t0_val)
                if rate == 0:
                    # No rate means no sample duration to extrapolate: the stream
                    # ends at its last timestamp.
                    stop_time = max(stop_time, self._ts_off + child.timestamps[-1])
                else:
                    gain = 1 / rate
                    stop_time = max(stop_time, self._ts_off + child.timestamps[-1] + gain)
                    stop_time = max(
                        stop_time,
                        self._ts_off + t0_val + (child.data.shape[0] + 1) * gain,
                    )
                tvec = child.timestamps[:] if is_event_series else child.timestamps
            else:
                rate = child.rate
                t0_val = child.starting_time
                gain = 1 / rate if rate != 0 else 1.0
                start_time = min(start_time, self._ts_off + t0_val)
                stop_time = max(
                    stop_time,
                    self._ts_off + t0_val + (child.data.shape[0] + 1) * gain,
                )
                tvec = child.starting_time + np.arange(child.data.shape[0]) / rate

            # Build axes metadata
            axes: dict[str, typing.Any] = {}
            if math.isclose(rate, 0.0):
                axes["time"] = AxisArray.CoordinateAxis(data=np.array([]), dims=["time"], unit="s")
            else:
                axes["time"] = AxisArray.LinearAxis.create_time_axis(fs=rate, offset=self._ts_off)
            if hasattr(child, "electrodes") and child.electrodes is not None:
                # ``child.electrodes`` is a DynamicTableRegion whose
                # ``.data`` holds the positional indices into the full
                # electrodes table. Subset with iloc so the returned
                # channel labels line up 1:1 with the data columns —
                # otherwise an ElectricalSeries that references a
                # strict subset of the electrodes table produces a
                # ch-axis whose length does not match data.shape[1].
                # One column, not the whole table. ``to_dataframe()`` materializes
                # every electrode column into pandas -- position, group, filtering,
                # whatever the writer stored -- to read one of them, and it costs
                # ~12 ms per electrical series at open. Indexing the column
                # directly is the same values for a thirtieth of the work.
                region_idx = np.asarray(child.electrodes.data)
                table = child.electrodes.table
                if self._structured_ch_axis:
                    # A record per channel, matching what a live source emits, so
                    # a graph replaying a file sees the axis it was written for.
                    axes["ch"] = AxisArray.CoordinateAxis(
                        data=build_channel_axis(table, region_idx, stream_key=matched_key),
                        dims=["ch"],
                        unit="struct",
                    )
                elif "label" in table.colnames:
                    # Decoded here, at the read boundary: these labels become the
                    # ch-axis coordinates every downstream name-based channel
                    # selection matches against.
                    ch_labels = as_text_array(np.asarray(table["label"].data[:])[region_idx])
                    axes["ch"] = AxisArray.CoordinateAxis(data=ch_labels, dims=["ch"])
                else:
                    # ``to_dataframe`` indexes by the table's ``id`` column, so the
                    # fallback names must come from ``id`` too -- not from the
                    # positional indices, which coincide with it only when the
                    # series references the whole table in order.
                    ids = np.asarray(table.id.data[:])[region_idx]
                    axes["ch"] = AxisArray.CoordinateAxis(
                        data=np.array([f"ch_{idx}" for idx in ids.tolist()]), dims=["ch"]
                    )
            elif child.data.ndim > 1:
                # No electrodes: a non-electrode stream (decoder output, kinematics) describes its channels in a
                #  ``<name>_channels`` table, if at all.
                ch = series_channel_axis(child, self._structured_ch_axis)
                if ch is not None:
                    axes["ch"] = AxisArray.CoordinateAxis(data=ch, dims=["ch"], unit="struct" if ch.dtype.names else "")

            # ``matched_key`` is the user-facing key — equal to ``child.name``
            # when there's no stream_keys filter or an exact match, or the
            # bare ``<key>`` portion when the user requested an unprefixed
            # device name and the container is ``"<manufacturer>_<key>"``.
            # A text series (markers, annotations) whose writer declared its
            # strings ASCII reads back as ``bytes``. Decode it once here rather
            # than at each slice: every caller then sees ``str`` regardless of
            # writer, and the three places that index ``dset`` -- both slicer
            # read paths and the iterator's -- can't each forget to. Safe to
            # materialize because text series are markers: short and few, on the
            # order of the interval tables already read whole just above.
            dset = as_text_array(child.data[:]) if _is_bytes_text(child.data) else child.data

            # Described, not applied: the reader's job is to say what the
            # stored samples mean, and ``NWBScalingUnit``'s is to act on it.
            scaling = describe_stream_scaling(
                dset,
                getattr(child, "channel_conversion", None),
                # One of the two things that make a stream convertible; the
                # other is its declared unit, which is what covers voltage
                # written as a plain TimeSeries. See ``is_voltage_stream``.
                is_electrical=isinstance(child, pynwb.ecephys.ElectricalSeries),
            )

            # Compute the channel fingerprint once, now. It is cached on the axis
            # and pickled with it, and every message from this stream reuses this
            # same axis object, so one checksum covers the whole file. Left cold it
            # would be computed by the first stateful consumer in this process --
            # and, since unpickling builds a new axis object per message, by the
            # first consumer in every other process, on every message.
            if "ch" in axes:
                axes["ch"].fingerprint

            self._streams[matched_key] = StreamInfo(
                dset=dset,
                template=AxisArray(
                    data=np.zeros((0,) + dset.shape[1:], dtype=dset.dtype),
                    dims=(["time", "ch"] + [f"dim_{_}" for _ in range(2, child.data.ndim)])
                    if child.data.ndim > 1
                    else ["time"],
                    axes=axes,
                    # No ``unit``: the data is stored counts, and calling counts
                    # volts is the whole bug. ``nwb_scaling`` says what they
                    # would become, and the transformer stamps ``unit`` once it
                    # has actually made them that.
                    attrs=scaling.as_attrs() if scaling is not None else {},
                    key=matched_key,
                    # Messages accumulate along `time`, whether it reads back as a
                    # regular LinearAxis or, across a gap, as per-sample
                    # coordinates. Everything else describes the recording.
                    stream_dim="time",
                ),
                fs=rate,
                t0=(
                    child.starting_time
                    if (hasattr(child, "starting_time") and child.starting_time is not None)
                    else child.timestamps[0]
                ),
                n_samples=child.data.shape[0],
                timestamps=tvec if has_timestamps else None,
                has_timestamps=has_timestamps,
                is_event=is_event_series,
                table_ref=None,
                scaling=scaling,
            )
            series[matched_key] = child
            partner_ts = device_ts.get(f"{child.name}_device_ts")
            if has_timestamps and partner_ts is not None and partner_ts.shape[0] == child.data.shape[0]:
                self._streams[matched_key].gap_times = partner_ts

        self._start_time = start_time
        self._stop_time = stop_time

        self._apply_dejitter()

        # After dejittering, so that the times compared are the ones the messages will carry.
        if self._skip_invalid_times and nwbfile.invalid_times is not None:
            for key, child in series.items():
                info = self._streams.get(key)
                if info is not None and not info.is_event:
                    info.skipped = self._find_skipped(info, child, nwbfile.invalid_times)

        # Every message is a `replace` of its stream's template, so this one id per stream covers them all.
        # The scaling is in attrs, which compute_config_id ignores, but it is what the values mean.
        for info in self._streams.values():
            config_id = compute_config_id(info.template)
            scaling = scaling_fingerprint(info.template.attrs)
            info.template.config_id = config_id if scaling is None else chain_config_id(config_id, scaling)

    @staticmethod
    def _events_info(key: str, table: typing.Any) -> StreamInfo:
        """An ``EventsTable`` as an event stream: one row per event, one text channel per column."""
        times = np.asarray(table["timestamp"].data[:], dtype=float)
        # Unlike a series' timestamps, rows may be in any order.
        order = np.argsort(times, kind="stable")
        columns = {c: _column_values(table[c], order, cast=False) for c in table.colnames if c != "timestamp"}
        skipped = [c for c, values in columns.items() if values is None]
        if skipped:
            ez.logger.warning(f"{key}: skipping columns that do not hold one value per event: {skipped}")
        columns = {c: as_text_array(values) for c, values in columns.items() if values is not None}
        times = times[order]
        if not columns:
            # Bare times, such as licks. A message with no channels would be taken for an empty one.
            columns = {"timestamp": as_text_array(times)}
        durations = table["duration"].data[:] if "duration" in table.colnames else 0.0
        ends = np.asarray(table["timestamp"].data[:], dtype=float) + np.nan_to_num(np.asarray(durations, dtype=float))

        dset = np.stack(list(columns.values()), axis=1)
        ch_axis = AxisArray.CoordinateAxis(data=np.array(list(columns)), dims=["ch"])
        ch_axis.fingerprint  # primed once for the file -- see `_load`
        return StreamInfo(
            dset=dset,
            template=AxisArray(
                data=np.zeros((0, len(columns)), dtype=dset.dtype),
                dims=["time", "ch"],
                axes={
                    "time": AxisArray.CoordinateAxis(data=np.array([]), dims=["time"], unit="s"),
                    "ch": ch_axis,
                },
                key=key,
                stream_dim="time",
            ),
            t0=float(times[0]),
            n_samples=len(times),
            timestamps=times,
            has_timestamps=True,
            is_event=True,
            t_stop=float(ends.max()),
            table_ref=table,
        )

    # --- Dejitter / clock reconstruction ---

    @staticmethod
    def _data_addr(dset: typing.Any) -> int | None:
        """Object-header address of an h5py dataset, or None if unavailable.

        Two streams whose ``data`` share an address are the same underlying
        object (a hard link) -- here, the ``/acquisition`` copy and its
        ``*_device_ts`` sibling in ``/processing`` are literally one dataset
        re-timestamped, which is the reliable structural signal that a stream is
        a re-timestamped fixed-rate acquisition. Non-datasets (materialized text
        arrays) and any error yield None, so the caller falls back to the name
        convention rather than crashing.
        """
        try:
            if isinstance(dset, h5py.Dataset):
                return int(h5py.h5o.get_info(dset.id).addr)
            if is_zarr_array(dset):  # same store + path = same array (a resolved link)
                return hash((str(dset.store), dset.path))
        except Exception:
            return None
        return None

    def _file_signature(self) -> str:
        """Cache key for the source file: path + size + mtime (path only for
        remote URLs, which have no cheap stat)."""
        p = str(self._filepath)
        if p.startswith("http"):
            return p
        try:
            st = os.stat(p)
            return f"{p}:{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            return p

    def _find_device_pairs(self) -> dict[str, str]:
        """Map each correctable converted stream to its ``*_device_ts`` partner.

        A stream is correctable when a sibling named ``<key>_device_ts`` exists
        and (when both expose an object address) the two share the same ``data``
        object. When addresses are unavailable the name convention alone is
        trusted; when addresses are available and differ, the pair is rejected.
        """
        pairs: dict[str, str] = {}
        suffix = "_device_ts"
        for k, info in self._streams.items():
            if k.endswith(suffix):
                continue
            if info.is_event or not info.has_timestamps or info.timestamps is None:
                continue
            dk = f"{k}{suffix}"
            dinfo = self._streams.get(dk)
            if dinfo is None or dinfo.timestamps is None:
                continue
            a = self._data_addr(info.dset)
            b = self._data_addr(dinfo.dset)
            if a is not None and b is not None and a != b:
                continue
            pairs[k] = dk
        return pairs

    def _resolve_groups(self, pairs: dict[str, str]) -> list[list[str]]:
        """Decide which correctable streams share a clock.

        Honours an explicit ``clock_groups`` override (keeping only correctable
        keys, with any leftover correctable stream as its own singleton);
        otherwise auto-detects from the device-time endpoints, which are two
        cheap scalar reads per stream rather than a full timestamp materialization.
        """
        if self._clock_groups is not None:
            groups = [[k for k in g if k in pairs] for g in self._clock_groups]
            groups = [g for g in groups if g]
            covered = {k for g in groups for k in g}
            groups.extend([k] for k in pairs if k not in covered)
            return groups

        endpoints: list[dict] = []
        for ck, dk in pairs.items():
            dts = self._streams[dk].timestamps
            endpoints.append({"key": ck, "t0": float(dts[0]), "tend": float(dts[-1]), "n": dts.shape[0]})
        return group_clocks(endpoints)

    def _replace_timestamps(self, conv_key: str, model: ClockModel) -> None:
        """Swap in reconstructed timestamps for a stream.

        ``info.t0`` is intentionally left as ``_load`` set it (the raw first
        timestamp): it feeds the iterator's epoch-scale chunk-grid subtraction,
        whose rounding is knife-edge sensitive, and keeping it identical to the
        non-dejitter path avoids dropping a boundary sample. The reconstructed
        first-sample time differs from the raw one only by sub-sample jitter, so
        the grid is unaffected while the per-sample ``timestamps`` -- what the
        gap-splitter and chunk anchoring actually read -- are the clean ones.
        """
        info = self._streams[conv_key]
        info.timestamps = ClockTimes(model, info.n_samples)

    def _apply_dejitter(self) -> None:
        """Reconstruct smoothed monotone timestamps for correctable streams.

        No-op unless ``dejitter`` is set and at least one stream carries a
        ``*_device_ts`` partner. Groups sharing a clock are reconstructed
        together (the cleanest member supplies the model); results are cached on
        disk keyed by file signature and fit params so repeat opens skip the work.
        """
        if not self._dejitter:
            return
        pairs = self._find_device_pairs()
        if not pairs:
            return

        params = (DEFAULT_DEJITTER_METHOD, DEFAULT_DEJITTER_KNOTS, self._real_gap_threshold, self._gap_tolerance)
        file_signature = self._file_signature()

        for group in self._resolve_groups(pairs):
            # The raw stamps' ends as well as the file's path, which is all there is to go on for a
            # remote file that may have been replaced.
            signature = {}
            for ck in group:
                raw = [self._streams[k].timestamps for k in (ck, pairs[ck])]
                signature[ck] = repr((file_signature, "knots", [(t.shape[0], float(t[0]), float(t[-1])) for t in raw]))
            cached = {}
            if self._dejitter_cache:
                cached = {
                    ck: [cache_lookup(signature[ck], name, params) for name in (ck, f"{ck}#gaps")] for ck in group
                }
            if cached and all(v is not None for pair in cached.values() for v in pair):
                for ck, (knots, gaps) in cached.items():
                    self._replace_timestamps(ck, ClockModel(*knots))
                    self._streams[ck].gaps = gaps
                continue

            # Cache miss somewhere in the group: fit the whole group (a shared model needs every
            # member). A stream on its own is read straight from the file, a part at a time. A group is
            # gone through several times, so it is loaded once: 16 bytes per sample per stream.
            members = []
            for ck in group:
                info = self._streams[ck]
                dataset, device = info.timestamps, self._streams[pairs[ck]].timestamps
                if len(group) > 1:
                    dataset, device = (np.asarray(t[:], dtype=float) for t in (dataset, device))
                period = 1.0 / float(info.fs) if info.fs else None
                members.append({"key": ck, "dataset": dataset, "device": device, "period": period})
            gaps = detect_group_gaps(members, self._real_gap_threshold, self._gap_tolerance)
            models = group_models(members, DEFAULT_DEJITTER_KNOTS, DEFAULT_DEJITTER_METHOD, gaps=gaps)
            for ck, model in models.items():
                self._replace_timestamps(ck, model)
                self._streams[ck].gaps = gaps[ck]
                if self._dejitter_cache:
                    cache_store(signature[ck], ck, params, np.stack((model.knots_x, model.knots_y)))
                    cache_store(signature[ck], f"{ck}#gaps", params, gaps[ck])

        self._prune_hidden_device_streams()
        self._recompute_time_bounds()

    def _recompute_time_bounds(self) -> None:
        """Recompute the global stop time over the real playback streams.

        A ``*_device_ts`` partner carries absolute PTP-epoch timestamps
        (~1.78e9 s), not session-relative ones. Their epoch values never lower
        the ``min`` that sets ``start_time`` (so :meth:`_load`'s value stands),
        but they do dominate the ``max`` that sets ``stop_time``, inflating it by
        a whole epoch and blowing up the iterator's chunk count. Only
        ``stop_time`` is recomputed here, excluding those partners by name;
        ``start_time`` is deliberately left untouched so it stays bit-for-bit
        equal to the non-dejitter path -- the iterator derives its chunk grid
        from ``start_time`` and each stream's ``t0`` via an epoch-scale
        subtraction whose rounding is knife-edge sensitive, so shifting
        ``start_time`` by even a reconstructed microsecond can drop a boundary
        sample. Mirrors the per-stream ``stop_time`` contribution in :meth:`_load`.
        """
        ts_off = float(self._ts_off)
        stop_time = -np.inf
        for key, info in self._streams.items():
            if key.endswith("_device_ts"):
                continue
            # ``float(...)``: ``info.fs`` is often a float32 rate attribute, and a
            # float32 ``gain`` would drag this epoch-scale (~1.78e9 s) sum down to
            # float32 under NumPy's weak-scalar promotion -- whose ULP up there is
            # ~128 s, enough to shift the bound by minutes. Keep every term a
            # Python float so the arithmetic stays float64.
            gain = 1.0 / float(info.fs) if info.fs else 1.0
            if info.t_stop is not None:
                stop_time = max(stop_time, ts_off + info.t_stop)
            elif info.has_timestamps and info.timestamps is not None:
                ts = info.timestamps
                if not info.fs:
                    # Mirrors :meth:`_load`: with no rate there is no sample
                    # duration to extrapolate.
                    stop_time = max(stop_time, ts_off + float(ts[-1]))
                else:
                    stop_time = max(stop_time, ts_off + float(ts[-1]) + gain)
                    stop_time = max(stop_time, ts_off + float(ts[0]) + (info.n_samples + 1) * gain)
            else:
                stop_time = max(stop_time, ts_off + float(info.t0) + (info.n_samples + 1) * gain)
        if np.isfinite(stop_time):
            self._stop_time = stop_time

    def _prune_hidden_device_streams(self) -> None:
        """Drop ``*_device_ts`` partners that were auto-added under a filter.

        Only removes partners the user did not explicitly request, so a filtered
        read exposes exactly the streams asked for while dejitter still had the
        device timebase it needed. No-op without a ``stream_keys`` filter (every
        stream is intentionally present then).
        """
        if not self._dejitter or self._stream_keys is None:
            return
        wanted = set(self._stream_keys)
        for k in list(self._streams):
            if k.endswith("_device_ts") and k not in wanted:
                del self._streams[k]

    # --- Public properties ---

    @property
    def ts_off(self) -> float:
        """Timestamp offset applied to all timestamps."""
        return self._ts_off

    @property
    def stream_names(self) -> list[str]:
        """Names of all discovered streams."""
        return list(self._streams.keys())

    @property
    def start_time(self) -> float:
        """Global start time across all streams (with ts_off applied)."""
        return self._start_time

    @property
    def stop_time(self) -> float:
        """Global stop time across all streams (with ts_off applied)."""
        return self._stop_time

    # The bounds of the whole file, whatever ``stream_keys`` asks for, and from stored values
    # only, so readers of different streams agree on them exactly. Sampled data sets them: event
    # tables can hold rows from long before it, or on another clock (see
    # ``NWBSink.write_annotation``), and count only in a file with nothing else.

    @functools.cached_property
    def file_start(self) -> float:
        """File-relative time of the first sample of any stream in the file (before ts_off)."""
        starts = [float(s.starting_time if s.timestamps is None else s.timestamps[0]) for s in self._sampled()]
        if not starts:
            starts = [float(times[0]) for times in self._event_times()]
        return min(starts, default=0.0)

    @functools.cached_property
    def file_end(self) -> float:
        """File-relative time at which the last stream in the file ends (before ts_off)."""
        ends = []
        for series in self._sampled():
            n = series.data.shape[0]
            if series.timestamps is None:
                ends.append(float(series.starting_time) + (n / series.rate if series.rate else 0.0))
                continue
            # The tail alone gives the sample period: no need to read every timestamp.
            tail = np.asarray(series.timestamps[max(0, n - 1024) : n], dtype=float)
            # No rate means no sample duration to add: the intervals are just waits between markers.
            rate = nominal_rate(series, tail)
            ends.append(float(tail[-1]) + (1.0 / rate if rate else 0.0))
        if not ends:
            ends = [float(times[-1]) for times in self._event_times()]
        return max(ends, default=0.0)

    def _sampled(self) -> list[pynwb.TimeSeries]:
        """Every non-empty series in the file but annotations and ``*_device_ts`` partners."""
        return [
            s
            for s in self._all_timeseries
            if s.data.size and not isinstance(s, pynwb.misc.AnnotationSeries) and not s.name.endswith("_device_ts")
        ]

    def _event_times(self) -> list[typing.Any]:
        """Start times of every non-empty event stream in the file."""
        times = [t.start_time for t in self._all_intervals if t is not None]
        times += [np.sort(t["timestamp"].data[:]) for t in self._all_events]
        times += [s.timestamps for s in self._all_timeseries if isinstance(s, pynwb.misc.AnnotationSeries)]
        return [t for t in times if len(t)]

    def get_stream_info(self, key: str) -> StreamInfo:
        """Return the StreamInfo for a given stream key."""
        return self._streams[key]

    # --- Gaps ---

    def segment_starts(self, stream_key: str, start_idx: int, stop_idx: int) -> np.ndarray:
        """Indices in ``[start_idx, stop_idx)`` of samples that begin a new segment.

        A sample begins a segment when a gap separates it from the one before: the
        interval between them exceeds one sample period by more than the larger of
        ``gap_tolerance`` and one period (or exceeds ``real_gap_threshold`` when
        that is set), and the samples after it sit later than those before it by
        at least half that threshold, which a lone late timestamp does not. See
        :func:`~ezmsg.nwb.clockmodel.find_real_gaps`.

        Intervals are read from the stream's ``*_device_ts`` partner when it has
        one, otherwise from its own timestamps, a chunk at a time. A dejittered
        stream's gaps were all found during that pass, with the threshold also
        widened to clear the stream's jitter. Rate-only streams, events and
        streams with no nominal rate have no gaps.
        """
        info = self._streams[stream_key]
        none = np.empty(0, dtype=int)
        if info.gaps is not None:
            starts = info.gaps + 1
        else:
            times = info.gap_times if info.gap_times is not None else info.timestamps
            if times is None or info.is_event or not info.fs or stop_idx <= start_idx:
                return none
            period = 1.0 / float(info.fs)
            threshold = self._real_gap_threshold
            if threshold is None:
                threshold = gap_threshold(period, self._gap_tolerance)
            # Enough either side for the sustained-shift check, and the sample before
            # ``start_idx`` so a gap on the chunk boundary is seen.
            lo = max(0, start_idx - 1 - GAP_VERIFY_WIN)
            hi = min(info.n_samples, stop_idx + GAP_VERIFY_WIN)
            starts = find_real_gaps(np.asarray(times[lo:hi], dtype=float), period, threshold) + lo + 1
        return starts[(starts >= start_idx) & (starts < stop_idx)]

    def _find_skipped(
        self, info: StreamInfo, series: pynwb.TimeSeries, table: typing.Any
    ) -> typing.Optional[np.ndarray]:
        """The sample runs of one stream that fall in *table*'s intervals, or None if there are none."""
        spans = np.column_stack([np.asarray(table[c].data[:], dtype=float) for c in ("start_time", "stop_time")])
        if "timeseries" in table.colnames:
            refs = [[ref.timeseries for ref in table["timeseries"][row]] for row in range(len(table))]
            spans = spans[[not named or any(s is series for s in named) for named in refs]]
        merged: list[list[float]] = []
        for start, stop in spans[np.argsort(spans[:, 0], kind="stable")].tolist():
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], stop)
            elif stop > start:
                merged.append([start, stop])
        spans = np.array([s for s in merged if s[1] - s[0] >= self._min_invalid_duration]).reshape(-1, 2)
        if not len(spans):
            return None
        if info.timestamps is None:
            # First sample at or after each time; the epsilon absorbs rounding, as in the iterator.
            skipped = np.ceil((spans - float(info.t0)) * info.fs - 1e-6)
            skipped = np.clip(skipped, 0, info.n_samples).astype(int)
        else:
            # Compared one by one: recorded timestamps can step backwards.
            times = np.asarray(info.timestamps[:], dtype=float)
            row = np.searchsorted(spans[:, 0], times, side="right") - 1
            inside = (row >= 0) & (times < spans[row, 1])
            skipped = np.flatnonzero(np.diff(inside, prepend=False, append=False)).reshape(-1, 2)
        skipped = skipped[skipped[:, 0] < skipped[:, 1]]
        return skipped if len(skipped) else None

    def runs(self, stream_key: str, start_idx: int, stop_idx: int) -> list[tuple[int, int, bool]]:
        """The unbroken runs of samples to send from ``[start_idx, stop_idx)``, in order.

        Each is ``(start, stop, new_segment)``. Runs end at gaps (see :meth:`segment_starts`)
        and at skipped ``invalid_times``, and what follows either begins a new segment.
        """
        pieces = [(start_idx, stop_idx)] if start_idx < stop_idx else []
        starts = set(self.segment_starts(stream_key, start_idx, stop_idx).tolist())
        skipped = self._streams[stream_key].skipped
        if skipped is not None:
            near = skipped[(skipped[:, 1] >= start_idx) & (skipped[:, 0] < stop_idx)]
            # Nothing came before a span at the very start, so no segment ends there.
            starts.update(near[near[:, 0] > 0, 1].tolist())
            edges = [start_idx, *near.ravel().tolist(), stop_idx]
            pieces = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if a < b]
        out = []
        for a, b in pieces:
            cuts = [a, *sorted(s for s in starts if a < s < b), b]
            out += [(c, d, c in starts) for c, d in zip(cuts, cuts[1:])]
        return out

    def index_at(self, stream_key: str, t: float) -> int:
        """Index of the first sample of a timestamped stream at or after file-relative time ``t``."""
        ts = self._streams[stream_key].timestamps
        # ponytail: reads every timestamp when they are still on disk. Only used on a
        # seek; bisect on disk instead if seeking a remote file gets slow.
        return int((ts if hasattr(ts, "searchsorted") else ts[:]).searchsorted(t, side="left"))

    def stop_index(self, stream_key: str, start_idx: int, t_end: float) -> int:
        """Index of the first sample at or after ``start_idx`` whose timestamp is not before ``t_end``."""
        info = self._streams[stream_key]
        ts = info.timestamps
        if hasattr(ts, "searchsorted"):
            return max(start_idx, int(ts.searchsorted(t_end, side="left")))
        # On disk: read forward only as far as needed, about a second at a time.
        step = max(int(info.fs), 1024)
        while start_idx < info.n_samples:
            block = np.asarray(ts[start_idx : start_idx + step])
            k = int(np.searchsorted(block, t_end, side="left"))
            if k < block.shape[0]:
                return start_idx + k
            start_idx += block.shape[0]
        return info.n_samples

    # --- Slicing methods ---

    def read_by_index(self, stream_key: str, start_idx: int, stop_idx: int) -> AxisArray:
        """Read continuous data by sample index range.

        For rate-only continuous streams. Returns an AxisArray with data[start_idx:stop_idx].
        """
        info = self._streams[stream_key]
        out_data = info.dset[start_idx:stop_idx]
        template = info.template

        if not hasattr(template.axes["time"], "gain") and info.timestamps is not None:
            # No rate, so no uniform axis to slide an ``offset`` along
            return replace(
                template,
                data=out_data,
                axes={
                    **template.axes,
                    "time": replace(
                        template.axes["time"],
                        data=self._ts_off + np.asarray(info.timestamps[start_idx:stop_idx]),
                    ),
                },
                key=stream_key,
            )

        if info.timestamps is not None and start_idx < len(info.timestamps):
            # Explicit timestamps are already absolute (file-relative) times.
            chunk_t0 = info.timestamps[start_idx]
        else:
            # Rate-only: ``start_idx`` is 0-based from the stream's own start, so
            # its absolute time is ``info.t0`` plus the within-stream offset.
            # Omitting ``info.t0`` would mis-time a stream whose ``starting_time``
            # is non-zero and disagree with the clock-driven producer's
            # ``file_t = t0 + idx/fs`` bookkeeping.
            chunk_t0 = float(info.t0) + template.axes["time"].gain * start_idx

        return replace(
            template,
            data=out_data,
            axes={
                **template.axes,
                "time": replace(
                    template.axes["time"],
                    offset=self._ts_off + chunk_t0,
                ),
            },
            key=stream_key,
        )

    def read_by_time(
        self, stream_key: str, t_start: float, t_end: float, gap_tol: float = DEFAULT_GAP_TOL
    ) -> AxisArray:
        """Read data by time window [t_start, t_end).

        For timestamped continuous streams and event/interval tables.
        t_start and t_end are in the same reference frame as the stored timestamps
        (i.e., file-relative, before ts_off).

        ``gap_tol`` is the gap threshold as a fraction of the nominal sample
        period (see :func:`find_gaps`). When a continuous window's samples are
        regularly spaced the result carries a cheap ``LinearAxis``; when the
        window straddles a gap, the time axis becomes a ``CoordinateAxis``
        carrying the true per-sample timestamps so the gap is represented
        faithfully instead of silently flattening post-gap samples onto a
        uniform axis. Ignored for event streams.
        """
        info = self._streams[stream_key]
        template = info.template

        if info.is_event:
            timestamps = info.timestamps
            start_idx = int(np.searchsorted(timestamps, t_start, side="left"))
            stop_idx = int(np.searchsorted(timestamps, t_end, side="left"))

            if start_idx >= stop_idx:
                return template  # Zero-length template

            # Return all events in the window as a single AxisArray.
            # Times come from ``info.timestamps`` -- the interval table's
            # ``start_time`` or the events table's ``timestamp`` copied at
            # discovery, or an annotation series' own timestamps -- so this path
            # never reaches into ``table_ref``, whose columns depend on the flavour.
            out_data = info.dset[start_idx:stop_idx]
            event_times = self._ts_off + np.asarray(timestamps[start_idx:stop_idx])

            return replace(
                template,
                data=out_data,
                axes={
                    **template.axes,
                    "time": replace(
                        template.axes["time"],
                        data=np.asarray(event_times),
                    ),
                },
                key=stream_key,
            )
        else:
            # Timestamped continuous stream
            if info.timestamps is None:
                raise ValueError(f"Stream '{stream_key}' has no explicit timestamps. Use read_by_index instead.")
            timestamps = info.timestamps
            # Materialize if h5py dataset for searchsorted
            ts_arr = timestamps if hasattr(timestamps, "searchsorted") else timestamps[:]
            start_idx = int(ts_arr.searchsorted(t_start, side="left"))
            stop_idx = int(ts_arr.searchsorted(t_end, side="left"))

            out_data = info.dset[start_idx:stop_idx]
            time_axis = template.axes["time"]
            ts_window = np.asarray(ts_arr[start_idx:stop_idx])
            has_gain = hasattr(time_axis, "gain")

            # A window straddling a gap (or any stream with no usable rate)
            # cannot be described by a uniform LinearAxis without misplacing
            # samples. Emit a CoordinateAxis carrying the true per-sample
            # timestamps instead — the same representation events use. Gap-free
            # windows keep the cheaper LinearAxis.
            emit_coords = (not has_gain) or find_gaps(ts_window, time_axis.gain, gap_tol).size > 0
            if emit_coords:
                return replace(
                    template,
                    data=out_data,
                    axes={
                        **template.axes,
                        "time": AxisArray.CoordinateAxis(
                            data=self._ts_off + ts_window,
                            dims=["time"],
                            unit=getattr(time_axis, "unit", "s"),
                        ),
                    },
                    key=stream_key,
                )

            if start_idx < len(ts_arr):
                chunk_t0 = ts_arr[start_idx]
            else:
                chunk_t0 = time_axis.gain * start_idx

            return replace(
                template,
                data=out_data,
                axes={
                    **template.axes,
                    "time": replace(
                        time_axis,
                        offset=self._ts_off + chunk_t0,
                    ),
                },
                key=stream_key,
            )

    # --- Lifecycle ---

    def close(self) -> None:
        """Close the underlying HDF5 file.

        ``getattr`` rather than ``self._io``: ``__del__`` also runs on an object
        whose ``__init__`` raised (an unusable argument combination, say), and
        that object never reached the assignment. Reading the attribute directly
        turns the real error into an ``AttributeError`` raised from a destructor,
        where it surfaces as an unrelated warning at an unrelated time.
        """
        io = getattr(self, "_io", None)
        if io is not None:
            io.close()
            self._io = None

    def __del__(self) -> None:
        self.close()
