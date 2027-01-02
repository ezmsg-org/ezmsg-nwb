"""Integration tests for read-time dejitter in NWBSlicer / NWBAxisArrayIterator."""

import numpy as np
import pytest
from conftest import (
    DEJITTER_GAP_AT,
    DEJITTER_GAP_S,
    DEJITTER_RATE,
    dejitter_timestamps,
)

from ezmsg.nwb.iterator import NWBAxisArrayIterator, NWBIteratorSettings
from ezmsg.nwb.slicer import NWBSlicer
from ezmsg.nwb.util import ReferenceClockType

GAIN = 1.0 / DEJITTER_RATE


def _n_gaps(ts, gain=GAIN, gap_tol=0.5):
    return int(np.sum(np.diff(ts) > gain * (1.0 + gap_tol)))


def test_raw_stream_actually_fragments(dejitter_nwb_path):
    """Sanity: without dejitter the converted timestamps do fragment."""
    _truth, converted, _device = dejitter_timestamps()
    assert _n_gaps(converted) > 50


def test_dejitter_eliminates_gaps_and_tracks_truth(dejitter_nwb_path):
    truth, _converted, _device = dejitter_timestamps()
    s = NWBSlicer(dejitter_nwb_path, stream_keys=["HUB"], dejitter=True)
    rec = np.asarray(s.get_stream_info("HUB").timestamps[:], dtype=float)
    s.close()
    assert np.all(np.diff(rec) >= 0), "must not run backwards"
    assert _n_gaps(rec) == 0, "must eliminate gaps"
    assert np.abs(rec - truth).max() < 0.01, "must track the clean truth"


def test_dejitter_off_leaves_raw_timestamps(dejitter_nwb_path):
    _truth, converted, _device = dejitter_timestamps()
    s = NWBSlicer(dejitter_nwb_path, stream_keys=["HUB"], dejitter=False)
    rec = np.asarray(s.get_stream_info("HUB").timestamps[:], dtype=float)
    s.close()
    assert np.allclose(rec, converted)


def test_device_partner_hidden_under_filter(dejitter_nwb_path):
    """A filtered read exposes only what was asked for; the auto-loaded
    ``*_device_ts`` partner is pruned after serving the reconstruction."""
    s = NWBSlicer(dejitter_nwb_path, stream_keys=["HUB"], dejitter=True)
    names = s.stream_names
    s.close()
    assert names == ["HUB"]


def test_device_partner_visible_without_filter(dejitter_nwb_path):
    s = NWBSlicer(dejitter_nwb_path, dejitter=True)
    names = set(s.stream_names)
    s.close()
    assert {"HUB", "HUB_device_ts"} <= names


def test_bounds_not_polluted_by_epoch_partner(dejitter_nwb_path):
    """Regression: the partner's absolute-epoch timestamps (plus an epoch-scale
    ts_off and a float32 rate) once inflated stop_time by a whole epoch, blowing
    up the iterator's chunk count. Bounds must stay at the session scale."""
    for keys in (["HUB"], None):
        s = NWBSlicer(dejitter_nwb_path, stream_keys=keys, dejitter=True)
        span = s.stop_time - s.start_time
        s.close()
        assert 2.0 < span < 10.0, f"span {span} not session-scale (keys={keys})"


def test_iterator_collapses_fragments(dejitter_nwb_path):
    def drain(dejitter):
        it = NWBAxisArrayIterator(
            NWBIteratorSettings(filepath=dejitter_nwb_path, chunk_dur=1.0, stream_keys=["HUB"], dejitter=dejitter)
        )
        msgs = list(it)
        it.close()
        return msgs

    off = drain(False)
    on = drain(True)
    # Jitter is not a gap either way: the stream is no longer split on it even
    # with dejitter off, where gaps are looked for on device time.
    assert len(on) == len(off)
    # No samples lost either way.
    assert sum(m.data.shape[0] for m in on) == sum(m.data.shape[0] for m in off)


def test_real_gap_preserved_by_default_guard(dejitter_gapped_nwb_path):
    """A genuine data gap survives reconstruction (auto guard on by default):
    the jump remains and the rest is still dejittered."""
    s = NWBSlicer(dejitter_gapped_nwb_path, stream_keys=["HUB"], dejitter=True)
    rec = np.asarray(s.get_stream_info("HUB").timestamps[:], dtype=float)
    s.close()
    dts = np.diff(rec)
    big = np.flatnonzero(dts > 0.1)
    assert big.size == 1 and big[0] == DEJITTER_GAP_AT - 1
    assert abs(dts[big[0]] - DEJITTER_GAP_S) < 0.02
    # Both sides are otherwise gap-free and monotone.
    assert _n_gaps(rec[:DEJITTER_GAP_AT]) == 0
    assert _n_gaps(rec[DEJITTER_GAP_AT:]) == 0
    assert np.all(dts >= 0)


def test_real_gap_smoothed_when_guard_disabled(dejitter_gapped_nwb_path):
    s = NWBSlicer(dejitter_gapped_nwb_path, stream_keys=["HUB"], dejitter=True, real_gap_threshold=float("inf"))
    rec = np.asarray(s.get_stream_info("HUB").timestamps[:], dtype=float)
    s.close()
    # Guard off -> the real gap is smoothed away; no large jump remains.
    assert np.max(np.diff(rec)) < 0.05


def test_real_gap_splits_iterator_chunk(dejitter_gapped_nwb_path):
    """With the gap preserved the iterator still emits a boundary there."""
    it = NWBAxisArrayIterator(
        NWBIteratorSettings(filepath=dejitter_gapped_nwb_path, chunk_dur=10.0, stream_keys=["HUB"], dejitter=True)
    )
    msgs = [m for m in it if m.data.shape[0]]  # not the end-of-stream markers
    it.close()
    # chunk_dur exceeds the record, so absent a gap this would be one message;
    # the preserved gap forces a split into two contiguous runs.
    assert len(msgs) == 2
    assert sum(m.data.shape[0] for m in msgs) == 3000


def test_dejitter_cache_reused_across_opens(dejitter_nwb_path, tmp_path, monkeypatch):
    """Second open of the same file loads reconstructed timestamps from cache."""
    import ezmsg.nwb.clockmodel as cm

    # The slicer's cache_lookup/cache_store are cm's functions, which read
    # cm.CACHE_DIR at call time -- so redirecting the dir is enough to isolate.
    monkeypatch.setattr(cm, "CACHE_DIR", tmp_path / "dejitter")

    s1 = NWBSlicer(dejitter_nwb_path, stream_keys=["HUB"], dejitter=True)
    rec1 = np.asarray(s1.get_stream_info("HUB").timestamps[:], dtype=float)
    s1.close()
    cache_files = list((tmp_path / "dejitter").glob("*.npy"))
    assert cache_files, "reconstruction should have been cached"

    s2 = NWBSlicer(dejitter_nwb_path, stream_keys=["HUB"], dejitter=True)
    rec2 = np.asarray(s2.get_stream_info("HUB").timestamps[:], dtype=float)
    s2.close()
    assert np.array_equal(rec1, rec2)


def test_dejitter_applies_to_a_stream_asked_for_by_its_short_name(tmp_path):
    """``HUB`` for ``Maker_HUB``: the partner has no electrode group to match the
    short name through, and used to be left out, silently skipping the dejitter."""
    from conftest import DEJITTER_N, _index_data, _write_dejitter_nwb

    _truth, converted, device = dejitter_timestamps()
    path = _write_dejitter_nwb(
        tmp_path / "prefixed.nwb", converted, device, _index_data(DEJITTER_N, 4), name="Maker_HUB", manufacturer="Maker"
    )
    s = NWBSlicer(path, stream_keys=["HUB"], dejitter=True, dejitter_cache=False)
    rec = np.asarray(s.get_stream_info("HUB").timestamps[:], dtype=float)
    names = s.stream_names
    s.close()
    assert names == ["HUB"]  # the partner stays hidden
    assert _n_gaps(rec) == 0
    assert not np.array_equal(rec, converted)


def test_a_lone_stream_is_never_loaded_whole(dejitter_gapped_nwb_path, tmp_path, monkeypatch):
    """Not to fit it, and not at all when the fit is cached, which takes a few kB."""
    import ezmsg.nwb.clockmodel as cm

    monkeypatch.setattr(cm, "CACHE_DIR", tmp_path / "dejitter")
    monkeypatch.setattr(cm, "BLOCK", 200)
    sizes = []
    load = cm._load
    monkeypatch.setattr(cm, "_load", lambda *args: sizes.append(len(load(*args))) or load(*args))

    def read():
        s = NWBSlicer(dejitter_gapped_nwb_path, stream_keys=["HUB"])
        info = s.get_stream_info("HUB")
        out = info.timestamps, info.timestamps[:], info.gaps
        s.close()
        return out

    lazy, first, gaps = read()
    assert isinstance(lazy, cm.ClockTimes)
    assert 0 < max(sizes) < 300
    assert gaps.size == 1

    sizes.clear()
    _, again, gaps_again = read()
    assert not sizes
    np.testing.assert_array_equal(again, first)
    np.testing.assert_array_equal(gaps_again, gaps)
    assert sum(f.stat().st_size for f in (tmp_path / "dejitter").iterdir()) < 5000


def test_the_cache_notices_a_replaced_file_without_a_stat(tmp_path, monkeypatch):
    """All a remote file has is its path, so its own timestamps have to tell."""
    from conftest import DEJITTER_N, _index_data, _write_dejitter_nwb

    import ezmsg.nwb.clockmodel as cm

    monkeypatch.setattr(cm, "CACHE_DIR", tmp_path / "dejitter")
    monkeypatch.setattr(NWBSlicer, "_file_signature", lambda self: "abfs://container/file.nwb")
    _truth, converted, device = dejitter_timestamps()
    for shift in (0.0, 5.0):
        path = _write_dejitter_nwb(tmp_path / f"{shift}.nwb", converted + shift, device, _index_data(DEJITTER_N, 4))
        s = NWBSlicer(path, stream_keys=["HUB"])
        assert abs(s.get_stream_info("HUB").timestamps[0] - converted[0] - shift) < 0.01
        s.close()


def _break_up_the_pair(src, path, n_device):
    """A copy whose partner has its own data, of *n_device* samples."""
    import shutil

    import h5py

    shutil.copy(src, path)
    with h5py.File(path, "a") as f:
        partner = f["processing/ecephys/HUB_device_ts"]
        data, stamps = partner["data"][:n_device], partner["timestamps"][:n_device]
        attrs = {name: dict(partner[name].attrs) for name in ("data", "timestamps")}
        for name, values in (("data", data), ("timestamps", stamps)):
            del partner[name]
            partner[name] = values
            partner[name].attrs.update(attrs[name])
    return path


def test_a_partner_with_its_own_copy_of_the_data_still_counts(dejitter_nwb_path, tmp_path):
    n = len(dejitter_timestamps()[0])
    times = []
    for path in (dejitter_nwb_path, _break_up_the_pair(dejitter_nwb_path, tmp_path / "copy.nwb", n)):
        s = NWBSlicer(path, stream_keys=["HUB"], dejitter_cache=False)
        times.append(s.get_stream_info("HUB").timestamps[:])
        assert s.stream_names == ["HUB"]
        s.close()
    np.testing.assert_array_equal(times[1], times[0])


@pytest.mark.parametrize("keys", [["HUB"], None])
def test_a_partner_that_does_not_match_is_reported_and_kept_out(dejitter_nwb_path, tmp_path, keys, caplog):
    """It is not listed unless asked for, and its epoch times do not stretch the file."""
    truth, converted, _device = dejitter_timestamps()
    path = _break_up_the_pair(dejitter_nwb_path, tmp_path / "short.nwb", len(truth) - 5)
    with caplog.at_level("WARNING", logger="ezmsg"):
        s = NWBSlicer(path, stream_keys=keys, reference_clock=ReferenceClockType.UNKNOWN, dejitter_cache=False)
    assert "HUB: not dejittered" in caplog.text
    assert ("HUB_device_ts" in s.stream_names) == (keys is None)
    np.testing.assert_array_equal(s.get_stream_info("HUB").timestamps[:], converted)
    assert s.stop_time < truth[-1] + 1
    s.close()
