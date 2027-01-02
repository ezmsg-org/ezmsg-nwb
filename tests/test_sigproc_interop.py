"""The reported scaling has to survive stages that walk attrs generically.

``ezmsg-sigproc``'s ``concat`` merges two messages' attrs. Before 3.13 it
rejected any value that was not a scalar, and it still cannot promote an unequal
one. A nested ``nwb_scaling`` dict raised ``TypeError`` there
even when both sides carried an identical one, so any concat touching an
NWB-sourced stream failed outright. Flat ``nwb_scaling_*`` keys fix that, and
give concat something it can act on: an unequal gain is promoted onto the ``ch``
axis, which is where a per-channel gain belongs.

Skipped unless the ``sigproc`` extra is installed.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from ezmsg.nwb import GAIN_ATTR, UNIT_ATTR, StreamScaling

concat = pytest.importorskip("ezmsg.sigproc.concat", reason="requires the 'sigproc' extra")


def message(gain, key: str) -> "np.ndarray":
    from ezmsg.util.messages.axisarray import AxisArray

    return AxisArray(
        data=np.zeros((10, 2), dtype=np.int16),
        dims=["time", "ch"],
        axes={
            "time": AxisArray.TimeAxis(fs=30000.0, offset=0.0),
            "ch": AxisArray.CoordinateAxis(data=np.array([f"{key}{i}" for i in range(2)]), dims=["ch"]),
        },
        attrs=StreamScaling(gain=gain, offset=0.0, unit="volts", applied=False, voltage=True).as_attrs(),
        key=key,
    )


def concatenate(a, b):
    processor = concat.ConcatProcessor(concat.ConcatSettings(axis="ch"))
    processor.push_a(a)
    processor.push_b(b)
    return asyncio.run(processor.__acall__())


def test_two_streams_with_the_same_scaling_concatenate():
    """The regression: this raised TypeError on the nested-dict form."""
    out = concatenate(message(0.25, "a"), message(0.25, "b"))

    assert out.data.shape == (10, 4)
    assert out.attrs[GAIN_ATTR] == 0.25
    assert out.attrs[UNIT_ATTR] == "volts"


def test_a_differing_gain_is_promoted_onto_the_ch_axis():
    """Two streams recorded at different gains describe their channels
    differently, so the gain stops being a property of the message and becomes
    one of each channel. A nested dict could never express that."""
    out = concatenate(message(0.25, "a"), message(0.50, "b"))

    assert GAIN_ATTR not in out.attrs
    assert GAIN_ATTR in (out.axes["ch"].data.dtype.names or ())
    np.testing.assert_allclose(out.axes["ch"].data[GAIN_ATTR], [0.25, 0.25, 0.50, 0.50])
    # The keys they agree on stay put.
    assert out.attrs[UNIT_ATTR] == "volts"


def test_a_promoted_gain_is_applied_per_channel():
    from ezmsg.nwb.convert import NWBScalingSettings, NWBScalingTransformer

    a, b = message(0.25, "a"), message(0.50, "b")
    a.data += 4
    b.data += 4
    out = NWBScalingTransformer(NWBScalingSettings())(concatenate(a, b))

    np.testing.assert_array_equal(out.data[0], [1.0, 1.0, 2.0, 2.0])
    assert out.attrs == {"unit": "volts"}
    assert GAIN_ATTR not in out.axes["ch"].data.dtype.names


def test_a_third_stream_is_scaled_or_refused():
    """Concat used to drop the third stream's gain, leaving 0 (ezmsg-sigproc#307). That has to be
    refused; a Concat that keeps the gain has it applied."""
    from ezmsg.nwb.convert import NWBScalingSettings, NWBScalingTransformer

    a, b, c = message(0.25, "a"), message(0.50, "b"), message(0.75, "c")
    for m in (a, b, c):
        m.data += 4
    joined = concatenate(concatenate(a, b), c)
    scale = NWBScalingTransformer(NWBScalingSettings())
    if joined.axes["ch"].data[GAIN_ATTR][-1] == 0:
        with pytest.raises(ValueError, match="2 of 6 elements"):
            scale(joined)
    else:
        np.testing.assert_array_equal(scale(joined).data[0], [1.0, 1.0, 2.0, 2.0, 3.0, 3.0])


def test_an_equal_vector_gain_is_never_applied_by_position():
    """ezmsg-sigproc 3.13 keeps a non-scalar attr when both inputs hold equal
    values. A vector gain only exists when a file's channel_conversion entries
    differ -- uniform ones collapse to a scalar in ``resolve_scaling``.

    The kept gain still has one entry per input channel, not per output channel,
    so ``NWBScalingTransformer`` refuses it rather than scale by position. Later
    versions of Concat refuse it themselves (ezmsg-sigproc#284)."""
    from ezmsg.nwb.convert import NWBScalingSettings, NWBScalingTransformer

    try:
        out = concatenate(message(np.array([0.25, 0.50]), "a"), message(np.array([0.25, 0.50]), "b"))
    except ValueError as e:
        assert "one entry per 'ch' element" in str(e)
        return

    assert out.data.shape == (10, 4)
    np.testing.assert_array_equal(out.attrs[GAIN_ATTR], [0.25, 0.50])
    np.testing.assert_array_equal(StreamScaling.from_attrs(out.attrs).gain, [0.25, 0.50])
    with pytest.raises(ValueError, match="does not fit"):
        NWBScalingTransformer(NWBScalingSettings())(out)


def test_an_unequal_vector_gain_is_still_rejected():
    """Known hole, left deliberately: concat cannot promote a non-scalar attr
    onto the ``ch`` axis, so two different per-channel gains still raise."""
    with pytest.raises(TypeError, match="ndarray"):
        concatenate(message(np.array([0.25, 0.50]), "a"), message(np.array([0.25, 0.75]), "b"))
