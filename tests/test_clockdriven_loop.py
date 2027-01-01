"""``loop=True``: passes follow each other as new segments, with no end-of-stream message."""

import asyncio

import numpy as np
import pytest
from conftest import GAPPY_GAIN, GAPPY_RATE, _index_data, _write_nwb
from ezmsg.util.messages.axisarray import AxisArray
from pynwb import TimeSeries
from pynwb.misc import AnnotationSeries

from ezmsg.nwb import NWBClockDrivenProducer, NWBClockDrivenSettings, ReferenceClockType
from ezmsg.nwb.slicer import NWBSlicer


@pytest.fixture(scope="module")
def mixed_nwb_path(tmp_path_factory):
    """Streams of different lengths, rates and kinds. The longest, ``Long``, is 2 s."""
    ts = np.arange(200) * GAPPY_GAIN
    late_gap = np.arange(150) * GAPPY_GAIN
    late_gap[140:145] += 0.4  # 1.80 .. 1.84
    late_gap[145:] += 0.45  # 1.90 .. 1.94: a second gap in the same, last 0.25 s window
    return _write_nwb(
        tmp_path_factory.mktemp("loop") / "loop.nwb",
        [
            TimeSeries(name="Long", data=_index_data(200), unit="V", timestamps=ts, description="d"),
            TimeSeries(name="Short", data=_index_data(50), unit="V", timestamps=ts[:50], description="d"),
            TimeSeries(name="LateGap", data=_index_data(150), unit="V", timestamps=late_gap, description="d"),
            TimeSeries(name="Rate", data=_index_data(60), unit="V", rate=30.0, starting_time=0.0, description="d"),
            TimeSeries(name="RateShort", data=_index_data(20), unit="V", rate=30.0, starting_time=0.0, description="d"),
            AnnotationSeries(name="Marks", data=["a", "b"], timestamps=[0.1, 0.9], description="d"),
        ],
        {"Long": GAPPY_RATE, "Short": GAPPY_RATE, "LateGap": GAPPY_RATE},
    )


def _producer(path, key, **kwargs):
    kwargs = {"loop": True, "reference_clock": ReferenceClockType.UNKNOWN, **kwargs}
    return NWBClockDrivenProducer(settings=NWBClockDrivenSettings(filepath=path, stream_key=key, **kwargs))


def _run(producer, n_ticks, dt=0.25):
    return [producer(AxisArray.LinearAxis(gain=dt, offset=i * dt)) for i in range(n_ticks)]


def _data(outs):
    return [o for o in outs if o is not None and o.data.size]


def _rows(outs):
    return np.concatenate([o.data[:, 0] for o in _data(outs)])


def _times(outs):
    return np.concatenate(
        [
            ax.data if hasattr(ax, "data") else ax.offset + ax.gain * np.arange(o.data.shape[0])
            for o in _data(outs)
            for ax in [o.axes["time"]]
        ]
    )


@pytest.mark.parametrize("key", ["Long", "Short", "LateGap", "Rate", "RateShort", "Marks"])
def test_bounds_are_the_files_whichever_stream_is_read(mixed_nwb_path, key):
    slicer = NWBSlicer(mixed_nwb_path, reference_clock=ReferenceClockType.UNKNOWN, stream_keys=[key])
    assert (slicer.file_start, slicer.file_end) == pytest.approx((0.0, 2.0))


@pytest.mark.parametrize("key, n", [("Long", 200), ("Short", 50), ("Rate", 60), ("RateShort", 20)])
@pytest.mark.parametrize("dt", [0.25, 0.1, 0.07, 0.3])
def test_every_pass_is_complete_and_starts_on_the_shared_clock(mixed_nwb_path, key, n, dt):
    per_pass = int(np.ceil(2.0 / dt - 1e-6))
    outs = _run(_producer(mixed_nwb_path, key), 3 * per_pass, dt)
    np.testing.assert_array_equal(_rows(outs), np.tile(np.arange(n), 3))
    # Each pass is one segment, with one config_id throughout and nothing between passes that
    # starts a segment without data: that would be an end-of-stream message.
    assert [o.segment for o in _data(outs)] == sorted(o.segment for o in _data(outs))
    assert {o.segment for o in outs if o is not None} == {0, 1, 2}
    assert len({o.config_id for o in _data(outs)}) == 1
    # Times keep increasing, and each pass starts where the clock is.
    times = _times(outs)
    assert np.all(np.diff(times) > 0)
    np.testing.assert_allclose(times[::n], np.arange(3) * per_pass * dt, atol=1e-6)


def test_events_loop_with_the_file(mixed_nwb_path):
    outs = _run(_producer(mixed_nwb_path, "Marks"), 16)
    assert np.concatenate([o.data for o in _data(outs)]).ravel().tolist() == ["a", "b", "a", "b"]
    np.testing.assert_allclose(_times(outs), [0.1, 0.9, 2.1, 2.9])
    assert [o.segment for o in _data(outs)] == [0, 0, 1, 1]


def test_samples_held_back_by_a_gap_at_the_end_are_sent_before_the_wrap(mixed_nwb_path):
    """Each gap defers what follows it by a tick, here past the wrap. The stream still sends every
    sample, then catches up with its siblings."""
    outs = _run(_producer(mixed_nwb_path, "LateGap"), 24)
    rows = _rows(outs)
    np.testing.assert_array_equal(rows[:300], np.tile(np.arange(150), 2))
    times = _times(outs)
    assert np.all(np.diff(times) > 0)
    np.testing.assert_allclose(times[[0, 150, 300]], [0.0, 2.0, 4.0], atol=1e-6)
    segs = [o.segment for o in _data(outs)]
    starts = [s for i, s in enumerate(segs) if i == 0 or s != segs[i - 1]]
    assert starts == list(range(len(starts)))  # one on at each gap and each wrap, never reused


def test_fixed_chunks_and_afap_clock(mixed_nwb_path):
    for key, n_time in (("Rate", 15), ("Long", 50)):
        outs = _run(_producer(mixed_nwb_path, key, n_time=n_time), 8, dt=0.0)
        assert [o.data.shape[0] for o in outs] == [n_time] * 8
        assert [o.segment for o in outs] == [0] * 4 + [1] * 4


def test_each_pass_begins_at_start_offset(mixed_nwb_path):
    outs = _run(_producer(mixed_nwb_path, "Long", start_offset=1.5), 4)
    np.testing.assert_array_equal(_rows(outs), np.tile(np.arange(150, 200), 2))
    np.testing.assert_allclose(_times(outs), 1.5 + np.arange(100) * GAPPY_GAIN)
    # Past the end there is nothing to repeat, so play the file from its beginning.
    outs = _run(_producer(mixed_nwb_path, "Long", start_offset=99.0), 8)
    np.testing.assert_array_equal(_rows(outs), np.arange(200))


def test_toggling_loop_does_not_reopen_the_file(mixed_nwb_path):
    producer = _producer(mixed_nwb_path, "Long", loop=False)
    outs = _run(producer, 10)
    slicer = producer._state.slicer
    assert [o.segment for o in outs] == [0] * 8 + [1] * 2  # played once, then the marker
    producer.update_settings(
        NWBClockDrivenSettings(
            filepath=mixed_nwb_path, stream_key="Long", reference_clock=ReferenceClockType.UNKNOWN, loop=True
        )
    )
    outs = _run(producer, 8)
    assert producer._state.slicer is slicer
    np.testing.assert_array_equal(_rows(outs), np.arange(200))
    assert {o.segment for o in outs} == {2}
    assert not producer.exhausted


def test_a_windowing_stage_restarts_at_the_wrap(mixed_nwb_path):
    pytest.importorskip("ezmsg.sigproc", reason="requires the 'sigproc' extra")
    from ezmsg.sigproc.window import WindowTransformer

    window = WindowTransformer(axis="time", newaxis="win", window_dur=0.3, window_shift=0.3, zero_pad_until="none")
    windows = [w for o in _data(_run(_producer(mixed_nwb_path, "Long"), 16)) for w in window(o).data]
    assert len(windows) == 12  # six whole windows a pass
    assert all(np.all(np.diff(w[:, 0]) == 1) for w in windows)  # none spans the wrap


def test_async_open_loops_too(mixed_nwb_path):
    producer = _producer(mixed_nwb_path, "Long")

    async def run():
        return [await producer.__acall__(AxisArray.LinearAxis(gain=0.5, offset=i * 0.5)) for i in range(8)]

    np.testing.assert_array_equal(_rows(asyncio.run(run())), np.tile(np.arange(200), 2))
