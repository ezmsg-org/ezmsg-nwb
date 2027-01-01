"""Clock-driven readers of one file share its start, so its streams play as they were recorded."""

import numpy as np
import pytest
from conftest import DEJITTER_N, _index_data, _write_nwb
from ezmsg.util.messages.axisarray import AxisArray
from pynwb import TimeSeries
from pynwb.misc import AnnotationSeries

from ezmsg.nwb import NWBClockDrivenProducer, NWBClockDrivenSettings, ReferenceClockType
from ezmsg.nwb.slicer import NWBSlicer

START = 10.0  # nothing in the file is at 0
WALL_CLOCK = 1.7e9


@pytest.fixture(scope="module")
def staggered_nwb_path(tmp_path_factory):
    ts = START + np.arange(300) / 100
    rate = dict(unit="V", rate=100.0, description="d")
    return _write_nwb(
        tmp_path_factory.mktemp("staggered") / "staggered.nwb",
        [
            TimeSeries(name="First", data=_index_data(300), starting_time=START, **rate),
            TimeSeries(name="LateRate", data=_index_data(100), starting_time=START + 1.003, **rate),
            TimeSeries(name="LateStamped", data=_index_data(100), unit="V", timestamps=ts[:100] + 1.003),
            # Before the first sample, during, and after the last.
            AnnotationSeries(name="Marks", data=list("abcd"), timestamps=[START - 5, START + 1.003, START + 2.9, 99.0]),
            # What NWBSink leaves for an annotation that arrives before any data.
            AnnotationSeries(name="Unanchored", data=["x"], timestamps=[WALL_CLOCK]),
        ],
        {"LateStamped": 100.0},
    )


def _play(path, key, n_ticks, dt=0.1, **kwargs):
    producer = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            filepath=path, stream_key=key, reference_clock=ReferenceClockType.UNKNOWN, **kwargs
        )
    )
    return [producer(AxisArray.LinearAxis(gain=dt, offset=i * dt)) for i in range(n_ticks)]


def _first_data_tick(outs):
    return next(i for i, o in enumerate(outs) if o is not None and o.data.size)


def _rows(outs):
    return np.concatenate([o.data[:, 0] for o in outs if o is not None and o.data.size]).tolist()


@pytest.mark.parametrize("key", ["First", "LateRate", "LateStamped", "Marks", "Unanchored"])
def test_sampled_data_sets_the_bounds(staggered_nwb_path, key):
    slicer = NWBSlicer(staggered_nwb_path, reference_clock=ReferenceClockType.UNKNOWN, stream_keys=[key])
    assert (slicer.file_start, slicer.file_end) == pytest.approx((START, START + 3.0))


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("key", ["LateRate", "LateStamped"])
def test_a_late_stream_waits_its_turn(staggered_nwb_path, key, loop):
    outs = _play(staggered_nwb_path, key, 60 if loop else 30, loop=loop)
    assert _first_data_tick(outs) == 10  # [1.0, 1.1) holds its first sample
    first = outs[10]
    assert first.axes["time"].offset == pytest.approx(START + 1.003)
    assert first.data.shape[0] == 10
    assert _rows(outs) == list(range(100)) * (2 if loop else 1)
    if loop:
        assert _first_data_tick(outs[30:]) == 10
        assert outs[40].axes["time"].offset == pytest.approx(START + 4.003)
        assert outs[40].segment == first.segment + 1


@pytest.mark.parametrize("key", ["LateRate", "LateStamped"])
def test_start_offset_counts_from_the_file_start(staggered_nwb_path, key):
    (out,) = _play(staggered_nwb_path, key, 1, start_offset=1.5)
    assert out.axes["time"].offset == pytest.approx(START + 1.503)
    assert out.data[0, 0] == 50


def test_fixed_chunks_wait_too(staggered_nwb_path):
    outs = _play(staggered_nwb_path, "LateRate", 30, n_time=10)
    assert _first_data_tick(outs) == 10
    assert _rows(outs) == list(range(100))


def test_events_play_with_the_data(staggered_nwb_path):
    outs = _play(staggered_nwb_path, "Marks", 60, loop=True)
    got = [(i, str(x)) for i, o in enumerate(outs) for x in o.data.ravel()]
    # "a" precedes the data, so it opens the pass; "d" follows it, so the loop leaves it out.
    one_pass = [(0, "a"), (10, "b"), (28, "c")]
    assert [x for _, x in got] == ["a", "b", "c"] * 2
    for (i, _), (j, _) in zip(got, one_pass + [(30 + i, x) for i, x in one_pass]):
        assert abs(i - j) <= 1  # START + 2.9 is a window edge
    assert not any(o.data.size for o in _play(staggered_nwb_path, "Unanchored", 60, loop=True))


def test_negative_start_offset_waits_and_repeats_nothing(staggered_nwb_path):
    outs = _play(staggered_nwb_path, "First", 41, start_offset=-1.0)
    assert _first_data_tick(outs) == 10
    assert _rows(outs) == list(range(300))
    outs = _play(staggered_nwb_path, "Marks", 41, start_offset=-1.0)
    assert [str(x) for o in outs for x in o.data.ravel()] == ["a", "b", "c"]


def test_a_file_of_events_alone_plays_from_its_first(tmp_path):
    marks = AnnotationSeries(name="Marks", data=["a", "b"], timestamps=[5.0, 6.0])
    path = _write_nwb(tmp_path / "events.nwb", [marks], {})
    outs = _play(path, "Marks", 4, dt=0.5, loop=True)
    assert [[str(x) for x in o.data.ravel()] for o in outs] == [["a"], ["b"], ["a"], ["b"]]


@pytest.mark.parametrize("loop", [False, True])
def test_dejittering_does_not_cost_the_first_sample(dejitter_gapped_nwb_path, loop):
    """Its corrected time can fall just before the raw one that the file's start comes from."""
    outs = _play(dejitter_gapped_nwb_path, "HUB", 80, loop=loop, dejitter_cache=False)
    rows = _rows(outs)
    assert rows[:DEJITTER_N] == list(range(DEJITTER_N))
    assert rows[DEJITTER_N : DEJITTER_N + 1] == ([0] if loop else [])
