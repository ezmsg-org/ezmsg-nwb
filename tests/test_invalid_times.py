"""``skip_invalid_times`` leaves out samples in ``invalid_times``, each span breaking the stream as a gap does."""

import datetime

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.misc import AnnotationSeries
from test_segments import assert_segment_rule

from ezmsg.nwb import (
    NWBAxisArrayIterator,
    NWBClockDrivenProducer,
    NWBClockDrivenSettings,
    NWBIteratorSettings,
    NWBSlicer,
    ReferenceClockType,
)

UNKNOWN = ReferenceClockType.UNKNOWN
DUR = 10.0
# Overlapping, out of order, shorter than a chunk, longer than a chunk, and between two samples.
SPANS = [(6.0, 7.5), (2.05, 2.35), (2.3, 2.45), (4.0, 4.1), (8.001, 8.004)]


def _times(name):
    regular = np.arange(int(DUR * 100)) / 100
    if name == "Gappy":
        return regular[(regular < 3.0) | (regular >= 3.5)]
    if name == "Irregular":
        return np.sort(np.random.default_rng(0).uniform(0, DUR, 200))
    return regular


def _write(path, spans, refs=None, names=("Rate", "Stamped", "Gappy", "Irregular")):
    """Streams whose samples are their own index. ``refs``: per span, the series it is about."""
    nwbfile = NWBFile("d", "i", datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc))
    series = {}
    for name in names:
        t = _times(name)
        when = {"rate": 100.0, "starting_time": 0.0} if name == "Rate" else {"timestamps": t}
        series[name] = TimeSeries(name=name, data=np.arange(len(t), dtype=float), unit="V", **when)
        nwbfile.add_acquisition(series[name])
    nwbfile.add_acquisition(AnnotationSeries(name="Marks", data=["a", "b"], timestamps=[1.0, 6.5]))
    for i, (start, stop) in enumerate(spans):
        extra = {"timeseries": [series[name] for name in refs[i]]} if refs else {}
        nwbfile.add_invalid_time_interval(start_time=start, stop_time=stop, **extra)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwbfile)
    return path


@pytest.fixture(scope="module")
def invalid_nwb_path(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("invalid") / "invalid.nwb", SPANS)


def _iterate(path, key, **kwargs):
    kwargs = {"skip_invalid_times": True, "stream_keys": [key], **kwargs}
    it = NWBAxisArrayIterator(NWBIteratorSettings(filepath=path, reference_clock=UNKNOWN, **kwargs))
    return it if kwargs.get("loop") else list(it)


def _clock(path, key, n_ticks=None, tick=0.1, **kwargs):
    kwargs = {"skip_invalid_times": True, **kwargs}
    producer = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(filepath=path, stream_key=key, reference_clock=UNKNOWN, **kwargs)
    )
    n_ticks = n_ticks or int(DUR / tick) + 10
    msgs = [producer(AxisArray.LinearAxis(gain=tick, offset=i * tick)) for i in range(n_ticks)]
    return [m for m in msgs if m is not None]


def _samples(msgs):
    """(segment, time, value) for every sample sent."""
    out = []
    for m in msgs:
        n, axis = m.data.shape[0], m.axes["time"]
        times = axis.data if hasattr(axis, "data") else axis.offset + axis.gain * np.arange(n)
        out += list(zip([m.segment] * n, np.asarray(times).tolist(), m.data.tolist()))
    return out


def _check(msgs, name, spans=SPANS, gaps=()):
    """Every sample outside *spans*, once, at its own time, with a new segment after each break alone."""
    assert_segment_rule(msgs)
    t = _times(name)
    valid = np.array([not any(a <= x < b for a, b in spans) for x in t])
    got = _samples(msgs)
    np.testing.assert_array_equal([v for _, _, v in got], np.flatnonzero(valid))
    np.testing.assert_allclose([x for _, x, _ in got], t[valid], atol=1e-9)
    index = np.flatnonzero(valid)
    breaks = (np.diff(index) > 1) | np.isin(t[index[1:]], gaps)
    np.testing.assert_array_equal(np.diff([s for s, _, _ in got]) > 0, breaks)


STREAMS = [("Rate", ()), ("Stamped", ()), ("Gappy", (3.5,)), ("Irregular", ())]


@pytest.mark.parametrize("name, gaps", STREAMS)
@pytest.mark.parametrize("chunk_dur, prefetch", [(1.0, 0), (0.3, 0), (20.0, 0), (1.0, 2)])
def test_iterator_skips_them(invalid_nwb_path, name, gaps, chunk_dur, prefetch):
    _check(_iterate(invalid_nwb_path, name, chunk_dur=chunk_dur, prefetch_chunks=prefetch), name, gaps=gaps)


@pytest.mark.parametrize("name, gaps", STREAMS)
@pytest.mark.parametrize("tick", [0.1, 0.03, 0.5])
def test_clock_driven_reader_skips_them(invalid_nwb_path, name, gaps, tick):
    _check(_clock(invalid_nwb_path, name, tick=tick), name, gaps=gaps)


def test_clock_driven_reader_skips_them_with_a_fixed_chunk_size(invalid_nwb_path):
    _check(_clock(invalid_nwb_path, "Rate", tick=0.0, n_time=7, n_ticks=200), "Rate")


@pytest.mark.parametrize("read", [_iterate, _clock])
@pytest.mark.parametrize("name", ["Rate", "Stamped"])
def test_off_by_default(invalid_nwb_path, read, name):
    _check(read(invalid_nwb_path, name, skip_invalid_times=False), name, spans=[])


@pytest.mark.parametrize("read", [_iterate, _clock])
def test_short_spans_can_be_ignored(invalid_nwb_path, read):
    """Overlapping ones are measured together: 2.05 to 2.45 is 0.4 s."""
    _check(read(invalid_nwb_path, "Rate", min_invalid_duration=0.35), "Rate", spans=SPANS[:3])


@pytest.mark.parametrize("read", [_iterate, _clock])
@pytest.mark.parametrize("name", ["Rate", "Stamped", "Irregular"])
@pytest.mark.parametrize("spans", [[(0.0, 2.5)], [(7.5, 99.0)], [(-5.0, 1.0), (4.0, 5.0), (9.0, 10.0)]])
def test_spans_at_the_ends(tmp_path, read, name, spans):
    """The first data is segment 0 or the seek's, and the end is still marked, once."""
    msgs = read(_write(tmp_path / "ends.nwb", spans, names=[name]), name)
    _check(msgs, name, spans=spans)
    data = [m for m in msgs if m.data.size]
    assert data[0].segment == 0
    assert {m.segment for m in msgs if m.segment > data[-1].segment} == {data[-1].segment + 1}


@pytest.mark.parametrize("read", [_iterate, _clock])
def test_a_stream_that_is_all_invalid_sends_no_samples(tmp_path, read):
    path = _write(tmp_path / "all.nwb", [(0.0, 99.0)], names=["Rate"])
    assert _samples(read(path, "Rate")) == []


def test_an_interval_about_some_series_leaves_the_others(tmp_path):
    spans = [(2.0, 3.0), (5.0, 6.0)]
    path = _write(
        tmp_path / "refs.nwb", spans, refs=[["Rate"], ["Rate", "Stamped"]], names=["Rate", "Stamped", "Gappy"]
    )
    msgs = _iterate(path, "Rate", stream_keys=["Rate", "Stamped", "Gappy"])
    _check([m for m in msgs if m.key == "Rate"], "Rate", spans=spans)
    _check([m for m in msgs if m.key == "Stamped"], "Stamped", spans=spans[1:])
    _check([m for m in msgs if m.key == "Gappy"], "Gappy", spans=[], gaps=(3.5,))


@pytest.mark.parametrize("read", [_iterate, _clock])
def test_events_are_kept(invalid_nwb_path, read):
    assert [(x, v) for _, x, v in _samples(read(invalid_nwb_path, "Marks"))] == [(1.0, "a"), (6.5, "b")]


@pytest.mark.parametrize("name", ["Rate", "Stamped"])
@pytest.mark.parametrize("spans", [SPANS, [(0.0, 1.0), (9.0, 99.0)], [(9.75, 9.85), (9.9, 9.95)]])
def test_looping_keeps_every_pass_aligned(tmp_path, name, spans):
    """The last case holds samples back past the end of a pass."""
    path = _write(tmp_path / "loop.nwb", spans, names=[name])
    t = _times(name)
    valid = t[[not any(a <= x < b for a, b in spans) for x in t]]

    it = _iterate(path, name, loop=True)
    looped = [next(it) for _ in range(45)]
    it.close()
    for msgs in (looped, _clock(path, name, n_ticks=130, tick=0.25, loop=True)):
        got = _samples(msgs)
        assert len(got) > 2.5 * len(valid)
        times = np.array([x for _, x, _ in got])
        np.testing.assert_allclose(times, (valid + DUR * np.arange(6)[:, None]).ravel()[: len(times)], atol=1e-9)
        np.testing.assert_allclose([v for _, _, v in got], np.round(times % DUR * 100) % 1000)
        assert_segment_rule(msgs)


def test_looping_a_stream_that_starts_late_sends_no_false_end(tmp_path):
    """Empty messages before its first sample of a pass stay in the last pass's segment."""
    nwbfile = NWBFile("d", "i", datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc))
    nwbfile.add_acquisition(TimeSeries(name="Main", data=np.zeros(400), unit="V", rate=100.0, starting_time=0.0))
    nwbfile.add_acquisition(TimeSeries(name="Late", data=np.zeros(200), unit="V", timestamps=1 + np.arange(200) / 100))
    with NWBHDF5IO(str(tmp_path / "late.nwb"), "w") as io:
        io.write(nwbfile)
    msgs = _clock(tmp_path / "late.nwb", "Late", n_ticks=16, tick=0.5, loop=True)
    assert_segment_rule(msgs)
    assert [m.segment for m in msgs if m.data.size] == [0] * 4 + [1] * 4


def test_the_table_itself_is_still_a_stream(tmp_path):
    """With no column but start and stop, as here, it used to stop the iterator."""
    path = _write(tmp_path / "table.nwb", [(1.0, 2.0), (4.0, 4.5)], names=["Rate"])
    msgs = [m for m in _iterate(path, None, stream_keys=None) if m.key == "invalid_times" and m.data.size]
    assert [(m.axes["time"].data.tolist(), m.data.tolist()) for m in msgs] == [([1.0], [["2.0"]]), ([4.0], [["4.5"]])]


def test_the_slicer_still_reads_skipped_samples_when_asked(invalid_nwb_path):
    slicer = NWBSlicer(invalid_nwb_path, reference_clock=UNKNOWN, skip_invalid_times=True)
    assert slicer.runs("Rate", 190, 260) == [(190, 205, False), (245, 260, True)]
    assert slicer.runs("Rate", 210, 230) == []
    assert slicer.read_by_index("Rate", 190, 260).data.shape == (70,)
