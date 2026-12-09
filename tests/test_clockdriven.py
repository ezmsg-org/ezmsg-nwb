"""Tests for NWBClockDrivenProducer."""

import threading

import numpy as np
import pytest
from conftest import GAPPY_N_POST, GAPPY_N_PRE, gappy_timestamps
from ezmsg.util.messages.axisarray import AxisArray, LinearAxis

from ezmsg.nwb.clockdriven import NWBClockDrivenProducer, NWBClockDrivenSettings
from ezmsg.nwb.util import ReferenceClockType


async def test_areset_state_runs_reset_in_worker_thread():
    """``_areset_state`` must offload sync ``_reset_state`` to a worker thread
    so the unit's event loop isn't blocked by the multi-second NWB open."""
    main_tid = threading.get_ident()
    seen_tids: list[int] = []

    class Spy(NWBClockDrivenProducer):
        def _reset_state(self, time_axis):
            seen_tids.append(threading.get_ident())
            super()._reset_state(time_axis)

    # Idle-mode (empty filepath/stream_key) short-circuits the slow NWB
    # I/O — we only want to assert the offload mechanism, not exercise
    # pynwb here.
    producer = Spy(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            filepath="",
            stream_key="",
            reference_clock=ReferenceClockType.UNKNOWN,
        )
    )
    seen_tids.clear()  # discard any eager-init invocation

    await producer._areset_state(LinearAxis(gain=0.05, offset=0.0))

    assert seen_tids == [t for t in seen_tids if t != main_tid], "_reset_state ran on the main event-loop thread"
    assert len(seen_tids) == 1, "_reset_state should run exactly once per _areset_state"


# --- Rate-only continuous stream ---


def test_rate_only_fixed_n_time(test_nwb_path):
    """Rate-only stream with fixed n_time produces correct chunk sizes."""
    settings = NWBClockDrivenSettings(
        fs=50.0,
        n_time=100,
        filepath=test_nwb_path,
        stream_key="BinnedSpikes",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    clock_tick = AxisArray.LinearAxis(gain=2.0, offset=0.0)
    result = producer(clock_tick)

    assert result is not None
    assert result.data.shape[0] == 100
    assert result.key == "BinnedSpikes"


def test_rate_only_variable_chunk(test_nwb_path):
    """Rate-only stream derives chunk size from clock gain when n_time is None."""
    settings = NWBClockDrivenSettings(
        fs=50.0,
        filepath=test_nwb_path,
        stream_key="BinnedSpikes",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    # 1 second at 50 Hz = 50 samples
    clock_tick = AxisArray.LinearAxis(gain=1.0, offset=0.0)
    result = producer(clock_tick)

    assert result is not None
    assert result.data.shape[0] == 50


def test_rate_only_auto_detect_fs(test_nwb_path):
    """Auto-detected fs (fs=0) uses the stream's nominal rate."""
    settings = NWBClockDrivenSettings(
        fs=0.0,  # auto-detect
        n_time=100,
        filepath=test_nwb_path,
        stream_key="BinnedSpikes",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    clock_tick = AxisArray.LinearAxis(gain=1.0, offset=0.0)
    result = producer(clock_tick)

    assert result is not None
    assert result.data.shape[0] == 100
    assert producer._state.detected_fs == 50.0


def test_rate_only_exhaustion(test_nwb_path):
    """Rate-only stream reports exhaustion when all data consumed."""
    settings = NWBClockDrivenSettings(
        fs=50.0,
        n_time=150,  # Read everything at once
        filepath=test_nwb_path,
        stream_key="BinnedSpikes",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)
    assert not producer.exhausted

    clock_tick = AxisArray.LinearAxis(gain=1.0, offset=0.0)
    result = producer(clock_tick)
    assert result is not None

    # All samples consumed, but the end-of-stream marker is still to come.
    assert not producer.exhausted
    eos = producer(clock_tick)
    assert eos.data.shape[0] == 0 and eos.segment == result.segment + 1
    assert producer.exhausted

    # Next call should return None
    result2 = producer(clock_tick)
    assert result2 is None


def test_rate_only_multiple_ticks(test_nwb_path):
    """Multiple clock ticks advance through the data correctly."""
    settings = NWBClockDrivenSettings(
        fs=50.0,
        n_time=25,
        filepath=test_nwb_path,
        stream_key="BinnedSpikes",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    results = []
    for i in range(5):
        clock_tick = AxisArray.LinearAxis(gain=1.0, offset=float(i))
        result = producer(clock_tick)
        assert result is not None
        results.append(result)

    # Total samples should be 5 * 25 = 125
    total = sum(r.data.shape[0] for r in results)
    assert total == 125


def test_rate_only_afap_mode(test_nwb_path):
    """AFAP mode (gain=0) with fixed n_time works."""
    settings = NWBClockDrivenSettings(
        fs=50.0,
        n_time=100,
        filepath=test_nwb_path,
        stream_key="BinnedSpikes",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    clock_tick = AxisArray.LinearAxis(gain=0.0, offset=0.0)
    result = producer(clock_tick)
    assert result is not None
    assert result.data.shape[0] == 100


# --- Timestamped continuous stream ---


def test_timestamped_continuous(test_nwb_path):
    """Timestamped continuous stream uses time-window extraction."""
    settings = NWBClockDrivenSettings(
        fs=0.0,  # auto-detect
        n_time=1000,  # ~1 second at 1000 Hz
        filepath=test_nwb_path,
        stream_key="Broadband",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    clock_tick = AxisArray.LinearAxis(gain=1.0, offset=0.0)
    result = producer(clock_tick)

    assert result is not None
    assert result.data.ndim == 2
    assert result.data.shape[1] == 8
    assert result.key == "Broadband"
    # Should get ~1000 samples for 1 second at 1000 Hz
    assert result.data.shape[0] >= 900


def test_timestamped_continuous_sequential_windows(test_nwb_path):
    """Sequential time windows don't overlap or skip data."""
    settings = NWBClockDrivenSettings(
        fs=0.0,
        filepath=test_nwb_path,
        stream_key="Broadband",
        reference_clock=ReferenceClockType.UNKNOWN,
        n_time=100,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    # Two adjacent 0.5-second windows
    r1 = producer(AxisArray.LinearAxis(gain=0.5, offset=0.0))
    r2 = producer(AxisArray.LinearAxis(gain=0.5, offset=0.5))

    assert r1 is not None
    assert r2 is not None

    # Combined should equal one 1-second window
    total = r1.data.shape[0] + r2.data.shape[0]
    r_full = NWBClockDrivenProducer(settings=settings)(AxisArray.LinearAxis(gain=1.0, offset=0.0))
    assert total == r_full.data.shape[0]


# --- Event/interval stream ---


def test_event_stream(test_nwb_path):
    """Event stream returns events within the time window."""
    settings = NWBClockDrivenSettings(
        fs=0.0,
        n_time=100,
        filepath=test_nwb_path,
        stream_key="trials",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    # First 5 seconds should have all 3 trials
    clock_tick = AxisArray.LinearAxis(gain=5.0, offset=0.0)
    result = producer(clock_tick)

    assert result is not None
    assert result.key == "trials"
    assert result.data.shape[0] == 3


def test_event_stream_empty_window(test_nwb_path):
    """Event stream returns empty result for window with no events.

    Starts playback past the end of the test file via ``start_offset``;
    with the new design the clock-tick offset is not a seek knob.
    """
    settings = NWBClockDrivenSettings(
        fs=0.0,
        n_time=100,
        filepath=test_nwb_path,
        stream_key="trials",
        reference_clock=ReferenceClockType.UNKNOWN,
        start_offset=99999.0,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    clock_tick = AxisArray.LinearAxis(gain=1.0, offset=0.0)
    result = producer(clock_tick)

    assert result is not None
    assert result.data.shape[0] == 0


def test_event_stream_not_exhausted(test_nwb_path):
    """Event streams never report exhausted (time-window based)."""
    settings = NWBClockDrivenSettings(
        fs=0.0,
        n_time=100,
        filepath=test_nwb_path,
        stream_key="trials",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    producer = NWBClockDrivenProducer(settings=settings)

    clock_tick = AxisArray.LinearAxis(gain=1.0, offset=0.0)
    producer(clock_tick)
    assert not producer.exhausted


# --- start_offset / playback_rate ---


def test_start_offset_rate_only(test_nwb_path):
    """start_offset shifts the initial sample index for rate-only streams."""
    settings = NWBClockDrivenSettings(
        fs=50.0,
        n_time=25,
        filepath=test_nwb_path,
        stream_key="BinnedSpikes",
        reference_clock=ReferenceClockType.UNKNOWN,
        start_offset=1.0,  # 1s * 50 Hz = 50 samples in
    )
    producer = NWBClockDrivenProducer(settings=settings)

    full = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            n_time=150,
            filepath=test_nwb_path,
            stream_key="BinnedSpikes",
            reference_clock=ReferenceClockType.UNKNOWN,
        )
    )(AxisArray.LinearAxis(gain=1.0, offset=0.0))

    result = producer(AxisArray.LinearAxis(gain=1.0, offset=0.0))
    assert result is not None
    # First 25 samples after the offset should equal full[50:75]
    import numpy as np

    np.testing.assert_array_equal(np.asarray(result.data), np.asarray(full.data[50:75]))


def test_start_offset_time_window(test_nwb_path):
    """start_offset shifts the file_t cursor for time-window streams."""
    settings_base = dict(
        fs=0.0,
        filepath=test_nwb_path,
        stream_key="Broadband",
        reference_clock=ReferenceClockType.UNKNOWN,
        n_time=100,
    )
    offset = NWBClockDrivenProducer(settings=NWBClockDrivenSettings(start_offset=0.5, **settings_base))
    baseline = NWBClockDrivenProducer(settings=NWBClockDrivenSettings(**settings_base))

    # At playback_rate=1, a 0.5s window from start_offset=0.5 should equal the
    # second half of a 1s window from start_offset=0.
    r_offset = offset(AxisArray.LinearAxis(gain=0.5, offset=0.0))
    r_full = baseline(AxisArray.LinearAxis(gain=1.0, offset=0.0))
    assert r_offset is not None
    assert r_full is not None
    # Compare the tails (second half of the full window).
    import numpy as np

    tail = np.asarray(r_full.data[-r_offset.data.shape[0] :])
    np.testing.assert_array_equal(np.asarray(r_offset.data), tail)


def test_playback_rate_doubles_chunk(test_nwb_path):
    """playback_rate scales variable-chunk size (rate-only path)."""
    base = NWBClockDrivenSettings(
        fs=50.0,
        filepath=test_nwb_path,
        stream_key="BinnedSpikes",
        reference_clock=ReferenceClockType.UNKNOWN,
    )
    normal = NWBClockDrivenProducer(settings=base)
    fast = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            filepath=test_nwb_path,
            stream_key="BinnedSpikes",
            reference_clock=ReferenceClockType.UNKNOWN,
            playback_rate=2.0,
        )
    )

    # 1s clock tick at fs=50 → 50 samples at 1x, 100 at 2x.
    r_normal = normal(AxisArray.LinearAxis(gain=1.0, offset=0.0))
    r_fast = fast(AxisArray.LinearAxis(gain=1.0, offset=0.0))

    assert r_normal.data.shape[0] == 50
    assert r_fast.data.shape[0] == 100


def test_playback_rate_time_window(test_nwb_path):
    """playback_rate widens the time-window advance per tick."""
    fast = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=0.0,
            filepath=test_nwb_path,
            stream_key="Broadband",
            reference_clock=ReferenceClockType.UNKNOWN,
            playback_rate=2.0,
            n_time=100,
        )
    )
    # 0.5s clock tick at 2x should pull ~1s of data.
    r = fast(AxisArray.LinearAxis(gain=0.5, offset=0.0))
    assert r is not None
    # ~1 second at 1000 Hz, allow slack for searchsorted boundaries.
    assert r.data.shape[0] >= 900


def test_playback_rate_zero_pauses(test_nwb_path):
    """playback_rate=0 halts emission without resetting state."""
    producer = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            filepath=test_nwb_path,
            stream_key="BinnedSpikes",
            reference_clock=ReferenceClockType.UNKNOWN,
            playback_rate=0.0,
        )
    )
    # Every tick should yield nothing, and the sample cursor must stay at 0.
    for _ in range(3):
        assert producer(AxisArray.LinearAxis(gain=1.0, offset=0.0)) is None
    assert producer._state.sample_idx == 0


# --- Timestamp gaps (Solution B) ---


def _gappy_producer(path, **overrides):
    settings = NWBClockDrivenSettings(
        fs=0.0,
        n_time=10,
        filepath=path,
        stream_key="Gappy",
        reference_clock=ReferenceClockType.UNKNOWN,
        **overrides,
    )
    return NWBClockDrivenProducer(settings=settings)


def test_clockdriven_clean_window_linear_axis(gappy_nwb_path):
    """A gap-free window emits a regular LinearAxis chunk."""
    p = _gappy_producer(gappy_nwb_path, start_offset=0.0)
    r = p(AxisArray.LinearAxis(gain=1.0, offset=0.0))  # window [0, 1.0)
    assert r is not None
    assert r.data.shape[0] == 100
    assert hasattr(r.axes["time"], "gain")  # LinearAxis
    assert not hasattr(r.axes["time"], "data")


def test_clockdriven_window_inside_gap_emits_empty(gappy_nwb_path):
    """During the gap the producer emits zero-length chunks (no fabricated
    data); the clock cursor still advances so sibling streams stay aligned."""
    p = _gappy_producer(gappy_nwb_path, start_offset=1.6)
    r = p(AxisArray.LinearAxis(gain=0.1, offset=0.0))  # window [1.6, 1.7) inside gap
    assert r is not None
    assert r.data.shape[0] == 0
    # Cursor advanced by dt (from t0 + start_offset = 1.6 to 1.7) despite
    # emitting nothing, so sibling producers on the same clock stay aligned.
    assert p._state.file_t == pytest.approx(1.7, abs=1e-9)


def test_clockdriven_window_spanning_gap_stops_at_the_gap(gappy_nwb_path):
    """A window containing samples on both sides of the gap emits only those
    before it. Those after it go out on the next tick, as a new segment, on their
    own regular LinearAxis."""
    p = _gappy_producer(gappy_nwb_path, start_offset=1.0)
    tick = AxisArray.LinearAxis(gain=2.0, offset=0.0)
    before = p(tick)  # window [1.0, 3.0): samples 100..199, gap after 149
    after = p(tick)  # window [3.0, 5.0), plus the 50 held back
    assert before.data.shape[0] == 50
    assert before.axes["time"].offset == pytest.approx(1.00, abs=1e-6)
    assert after.data.shape[0] == 150
    assert after.axes["time"].offset == pytest.approx(2.50, abs=1e-6)
    assert after.segment == before.segment + 1
    np.testing.assert_array_equal(after.data[:, 0], np.arange(150, 300, dtype=np.float32))


def test_clockdriven_gap_on_window_boundary_starts_a_segment(gappy_nwb_path):
    """Ticks that land in the gap are empty and keep the run's segment (no marker); it goes up by
    one on the first tick that has a sample from after the gap."""
    p = _gappy_producer(gappy_nwb_path, start_offset=1.0)
    tick = AxisArray.LinearAxis(gain=0.5, offset=0.0)
    out = [p(tick) for _ in range(4)]  # [1.0,1.5) [1.5,2.0) [2.0,2.5) [2.5,3.0)
    assert [m.data.shape[0] for m in out] == [50, 0, 0, 50]
    assert [m.segment for m in out] == [0, 0, 0, 1]


def test_clockdriven_seek_starts_a_segment(gappy_nwb_path):
    p = _gappy_producer(gappy_nwb_path, start_offset=0.0)
    tick = AxisArray.LinearAxis(gain=0.1, offset=0.0)
    first = p(tick)
    p.seek(0.0)  # back to the same place: still not a continuation
    again = p(tick)
    assert again.segment == first.segment + 1
    np.testing.assert_array_equal(again.data, first.data)


def test_clockdriven_gap_tol_is_deprecated(gappy_nwb_path):
    with pytest.warns(DeprecationWarning, match="gap_tolerance"):
        _gappy_producer(gappy_nwb_path, gap_tol=0.5)


def test_clockdriven_infinite_gap_threshold_ignores_the_gap(gappy_nwb_path):
    """An infinite real_gap_threshold keeps a gap-spanning window whole."""
    p = _gappy_producer(gappy_nwb_path, start_offset=1.0, real_gap_threshold=float("inf"))
    r = p(AxisArray.LinearAxis(gain=2.0, offset=0.0))
    assert r is not None
    assert hasattr(r.axes["time"], "gain")  # LinearAxis despite the gap
    assert r.data.shape[0] == 100


def test_clockdriven_sweep_across_gap_preserves_all_samples(gappy_nwb_path):
    """Sweeping the whole stream tick-by-tick recovers every sample in order:
    no data lost in the gap, no duplication, cursor advances monotonically."""
    p = _gappy_producer(gappy_nwb_path, start_offset=0.0)
    chunks = []
    # 40 ticks * 0.1 s = 4.0 s covers the full 0..3.99 s stream.
    for _ in range(40):
        r = p(AxisArray.LinearAxis(gain=0.1, offset=0.0))
        if r is not None and r.data.shape[0] > 0:
            chunks.append(np.asarray(r.data))
    data = np.concatenate(chunks, axis=0)
    n = len(gappy_timestamps())
    assert data.shape[0] == n
    np.testing.assert_array_equal(data[:, 0], np.arange(n, dtype=np.float32))


def test_clockdriven_two_producers_stay_synced_across_gap(gappy_and_clean_nwb_path):
    """The core Solution-B guarantee: one producer per container, both on the
    same clock. A gap in ``Gappy`` makes it emit empty chunks for a few ticks
    while ``Clean`` keeps producing — yet their cursors never diverge, because
    every producer advances ``file_t`` by the same ``dt`` regardless of gaps.
    This is the multi-container (CA001-style) playback case.
    """

    def producer(key):
        return NWBClockDrivenProducer(
            settings=NWBClockDrivenSettings(
                fs=0.0,
                n_time=10,
                filepath=gappy_and_clean_nwb_path,
                stream_key=key,
                reference_clock=ReferenceClockType.UNKNOWN,
                start_offset=0.0,
            )
        )

    pg, pc = producer("Gappy"), producer("Clean")
    g_total = c_total = 0
    gap_tick_seen = False  # a tick where Gappy is empty but Clean still produces
    g_chunks = []
    # 0.5 s windows; the 1.0 s gap (1.49..2.50) lands wholly inside ticks 3 & 4.
    for _ in range(9):
        tick = AxisArray.LinearAxis(gain=0.5, offset=0.0)
        rg, rc = pg(tick), pc(tick)
        # Cursors stay in lockstep on every single tick — the sync invariant.
        assert pg._state.file_t == pytest.approx(pc._state.file_t, abs=1e-9)
        gn = 0 if rg is None else rg.data.shape[0]
        cn = 0 if rc is None else rc.data.shape[0]
        if gn == 0 and cn > 0:
            gap_tick_seen = True
        if gn:
            g_chunks.append(np.asarray(rg.data))
        g_total += gn
        c_total += cn

    assert gap_tick_seen, "expected ticks where the gappy stream was empty while the clean stream produced"
    # No samples lost or duplicated in either container.
    assert g_total == GAPPY_N_PRE + GAPPY_N_POST
    assert c_total == 400
    # Gappy data still in order across the gap.
    g_data = np.concatenate(g_chunks, axis=0)
    np.testing.assert_array_equal(g_data[:, 0], np.arange(g_total, dtype=np.float32))


# --- Unit class ---


def test_unit_class_creation():
    """NWBClockDrivenUnit can be instantiated."""
    from ezmsg.nwb.clockdriven import NWBClockDrivenUnit

    unit = NWBClockDrivenUnit()
    assert hasattr(unit, "INPUT_CLOCK")
    assert hasattr(unit, "OUTPUT_SIGNAL")


def test_idle_startup_with_empty_filepath_does_not_raise():
    """Producer constructed with an empty filepath stays idle without raising.

    Matches the GUI startup path where the user launches with no NWB file
    selected yet; ticks should return None until a settings push lands a
    filepath.
    """
    producer = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            n_time=25,
            filepath="",  # idle — no file yet
            stream_key="",
            reference_clock=ReferenceClockType.UNKNOWN,
        )
    )
    for _ in range(3):
        assert producer(AxisArray.LinearAxis(gain=1.0, offset=0.0)) is None
    assert producer._state.slicer is None
    assert not producer.exhausted


def test_idle_startup_then_populate_filepath_recovers(test_nwb_path):
    """Going from empty filepath → valid filepath via a fresh producer works.

    Simulates NWBClockDrivenUnit.on_settings routing through _RESET_FIELDS:
    the Unit rebuilds the producer when ``filepath`` changes, and the new
    producer's first tick loads the file.
    """
    idle = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            n_time=25,
            filepath="",
            stream_key="",
            reference_clock=ReferenceClockType.UNKNOWN,
        )
    )
    assert idle(AxisArray.LinearAxis(gain=1.0, offset=0.0)) is None

    # Unit would recreate the producer with the new filepath; simulate.
    live = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            n_time=25,
            filepath=str(test_nwb_path),
            stream_key="BinnedSpikes",
            reference_clock=ReferenceClockType.UNKNOWN,
        )
    )
    result = live(AxisArray.LinearAxis(gain=1.0, offset=0.0))
    assert result is not None
    assert result.data.shape[0] == 25


def test_seek_preserves_slicer(test_nwb_path):
    """seek() moves the cursor without touching the open file handle."""
    producer = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            n_time=25,
            filepath=test_nwb_path,
            stream_key="BinnedSpikes",
            reference_clock=ReferenceClockType.UNKNOWN,
        )
    )
    producer(AxisArray.LinearAxis(gain=1.0, offset=0.0))  # force _reset_state
    slicer_before = producer._state.slicer

    producer.seek(1.0)
    assert producer._state.slicer is slicer_before  # same file handle
    assert producer._state.sample_idx == 50
    assert producer._state.file_t == producer._state.t0 + 1.0

    # Next read continues from the new cursor.
    r = producer(AxisArray.LinearAxis(gain=1.0, offset=0.0))
    assert r is not None
    assert r.data.shape[0] == 25
    assert producer._state.sample_idx == 75


def test_a_seek_during_the_file_open_is_not_lost(test_nwb_path):
    """The open runs in a worker thread; a scrub pushed meanwhile skips its own
    seek and must be applied once the open finishes."""
    import asyncio
    import dataclasses

    producer = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(
            fs=50.0,
            n_time=25,
            filepath=test_nwb_path,
            stream_key="BinnedSpikes",
            reference_clock=ReferenceClockType.UNKNOWN,
        )
    )
    opening, release = threading.Event(), threading.Event()
    reset = producer._reset_state

    def slow_reset(time_axis):
        reset(time_axis)  # sought to the offset in force when the open began
        opening.set()
        release.wait(5)

    producer._reset_state = slow_reset

    async def scenario():
        tick = asyncio.ensure_future(producer.__acall__(AxisArray.LinearAxis(gain=1.0, offset=0.0)))
        await asyncio.to_thread(opening.wait, 5)
        producer.update_settings(dataclasses.replace(producer.settings, start_offset=1.0))
        release.set()
        return await tick

    asyncio.run(scenario())
    assert producer._state.sample_idx == 50 + 25  # sought to 1 s (50 samples), then read one chunk
