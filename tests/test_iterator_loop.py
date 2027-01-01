"""``NWBIteratorSettings(loop=True)``: every stream wraps with the file, as a new segment."""

import asyncio
import gc
import itertools
import weakref

import numpy as np
import pytest
from conftest import GAPPY_GAIN, GAPPY_RATE, _index_data, _write_nwb
from pynwb import TimeSeries
from pynwb.misc import AnnotationSeries

from ezmsg.nwb import NWBAxisArrayIterator, NWBIteratorSettings, NWBIteratorUnit, ReferenceClockType

N_ROWS = {"Long": 200, "Short": 50, "Late": 60, "Gap": 100, "Rate": 60, "Irregular": 4}
START = {"Long": 0.0, "Short": 0.0, "Late": 1.0, "Gap": 0.0, "Rate": 0.0, "Irregular": 0.05}


@pytest.fixture(scope="module")
def loop_nwb_path(tmp_path_factory):
    """Streams that start and end at different times. The sampled data spans 0 to 2 s."""
    ts = np.arange(200) * GAPPY_GAIN
    gap = ts[:100] + np.where(np.arange(100) >= 50, 0.5, 0.0)

    def series(name, timestamps):
        data = _index_data(len(timestamps))
        return TimeSeries(name=name, data=data, unit="V", timestamps=timestamps, description="d")

    return _write_nwb(
        tmp_path_factory.mktemp("iterator_loop") / "loop.nwb",
        [
            series("Long", ts),
            series("Short", ts[:50]),
            series("Late", 1.0 + ts[:60]),
            series("Gap", gap),
            series("Irregular", np.array([0.05, 0.06, 0.07, 1.7])),
            TimeSeries(name="Rate", data=_index_data(60), unit="V", rate=30.0, starting_time=0.0, description="d"),
            # The last one is past the end of the sampled data.
            AnnotationSeries(name="Marks", data=["a", "b", "c"], timestamps=[0.1, 0.9, 2.6], description="d"),
        ],
        {"Long": GAPPY_RATE, "Short": GAPPY_RATE, "Late": GAPPY_RATE, "Gap": GAPPY_RATE},
    )


def _settings(path, **kwargs):
    kwargs = {"loop": True, "reference_clock": ReferenceClockType.UNKNOWN, **kwargs}
    return NWBIteratorSettings(filepath=path, **kwargs)


def _play(path, until, **kwargs):
    """Messages by stream, up to the first that starts at or after *until* seconds."""
    it = NWBAxisArrayIterator(_settings(path, **kwargs))
    out = {}
    for msg in it:
        if msg.data.size and _times([msg])[0] >= until:
            break
        out.setdefault(msg.key, []).append(msg)
    it.close()
    return out


def _data(msgs):
    return [m for m in msgs if m.data.size]


def _times(msgs):
    return np.concatenate(
        [
            ax.data if hasattr(ax, "data") else ax.offset + ax.gain * np.arange(m.data.shape[0])
            for m in _data(msgs)
            for ax in [m.axes["time"]]
        ]
    )


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("chunk_dur, pass_dur", [(0.25, 2.0), (0.3, 2.1), (1.0, 2.0), (5.0, 5.0)])
def test_every_pass_is_complete_and_aligned(loop_nwb_path, prefetch, chunk_dur, pass_dur):
    outs = _play(loop_nwb_path, 3 * pass_dur, chunk_dur=chunk_dur, prefetch_chunks=prefetch)

    for key, n in N_ROWS.items():
        msgs, times = outs[key], _times(outs[key])
        np.testing.assert_array_equal(np.concatenate([m.data[:, 0] for m in _data(msgs)]), np.tile(np.arange(n), 3))
        assert np.all(np.diff(times) > 0), key
        np.testing.assert_allclose(times[::n], START[key] + np.arange(3) * pass_dur, atol=1e-6)
        assert len({m.config_id for m in _data(msgs)}) == 1

        # Segments only ever change on a message with data, by one. ``Gap`` has two a pass.
        segments = [m.segment for m in msgs]
        starts = [m for prev, m in itertools.pairwise(msgs) if m.segment != prev.segment]
        assert all(m.data.size for m in starts), f"{key} sent an end-of-stream message"
        assert sorted(set(segments)) == list(range(6 if key == "Gap" else 3))
        assert segments == sorted(segments)

    marks = _data(outs["Marks"])
    assert [str(m.data.ravel()[0]) for m in marks] == ["a", "b"] * 3
    np.testing.assert_allclose(_times(marks), np.add.outer(np.arange(3) * pass_dur, [0.1, 0.9]).ravel())
    assert [m.segment for m in marks] == [0, 0, 1, 1, 2, 2]


@pytest.mark.parametrize("key", ["Short", "Late", "Marks"])
def test_the_pass_is_the_files_whichever_stream_is_read(loop_nwb_path, key):
    alone = _play(loop_nwb_path, 6.0, chunk_dur=0.25, stream_keys=[key])[key]
    together = _play(loop_nwb_path, 6.0, chunk_dur=0.25)[key]
    np.testing.assert_allclose(_times(alone), _times(together))


def test_dejittered_times_do_not_step_back_at_the_wrap(dejitter_nwb_path):
    """Dejittering can leave a stream longer than the file's stored times say it is. With a
    file of exactly four chunks, that has to cost a fifth rather than overlap the passes."""
    it = NWBAxisArrayIterator(_settings(dejitter_nwb_path, stream_keys=["HUB"]))
    slicer = it.state.slicer
    duration, n = slicer.file_end - slicer.file_start, slicer.get_stream_info("HUB").n_samples
    it.close()

    it = NWBAxisArrayIterator(_settings(dejitter_nwb_path, stream_keys=["HUB"], chunk_dur=duration / 4))
    assert it.state.n_chunks == 5
    times = _times([next(it) for _ in range(15)])
    it.close()
    assert len(times) == 3 * n
    assert times[n] > times[n - 1] and times[2 * n] > times[2 * n - 1]


def test_a_file_with_only_one_event(tmp_path):
    path = _write_nwb(
        tmp_path / "one.nwb", [AnnotationSeries(name="Marks", data=["a"], timestamps=[3.0], description="d")], {}
    )
    it = NWBAxisArrayIterator(_settings(path, chunk_dur=0.5))
    msgs = [next(it) for _ in range(3)]
    np.testing.assert_allclose(_times(msgs), [3.0, 3.5, 4.0])
    assert [m.segment for m in msgs] == [0, 1, 2]


@pytest.mark.parametrize("prefetch", [0, 2])
def test_the_unit_sends_nothing_empty_and_does_not_terminate(loop_nwb_path, prefetch):
    """``NWBIteratorUnit`` passes on an empty message only when its segment is new."""
    unit = NWBIteratorUnit(_settings(loop_nwb_path, chunk_dur=0.25, prefetch_chunks=prefetch))

    async def run():
        unit.create_producer()
        gen = unit.produce()
        msgs = [(await anext(gen))[1] for _ in range(200)]
        await gen.aclose()
        return msgs

    msgs = asyncio.run(run())
    assert all(m.data.size for m in msgs)
    assert max(m.segment for m in msgs if m.key == "Late") >= 2
    assert not unit.producer.exhausted
    unit.producer.close()


@pytest.mark.parametrize("how", ["close", "drop"])
def test_the_prefetch_thread_stops_mid_pass(loop_nwb_path, how):
    it = NWBAxisArrayIterator(_settings(loop_nwb_path, chunk_dur=0.25, prefetch_chunks=2))
    for _ in range(100):
        next(it)
    thread = it.state.prefetch_thread
    assert thread.is_alive()
    if how == "close":
        it.close()
    else:
        ref = weakref.ref(it)
        del it
        gc.collect()
        assert ref() is None
    thread.join(timeout=5.0)
    assert not thread.is_alive()
