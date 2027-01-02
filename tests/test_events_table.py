"""An ``EventsTable`` in ``/events`` reads back as an event stream, beside ``AnnotationSeries``."""

import datetime

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.event import EventsTable
from pynwb.misc import AnnotationSeries

from ezmsg.nwb import (
    NWBAxisArrayIterator,
    NWBClockDrivenProducer,
    NWBClockDrivenSettings,
    NWBIteratorSettings,
    NWBSinkConsumer,
    NWBSinkSettings,
    NWBSlicer,
    ReferenceClockType,
)

START = datetime.datetime(2024, 1, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
UNKNOWN = ReferenceClockType.UNKNOWN


def _table(name, rows, columns=(), **kwargs):
    table = EventsTable(name=name, description="d")
    for column in columns:
        table.add_column(column, "d", **kwargs)
    for row in rows:
        table.add_event(**row)
    return table


def _write(path, tables, acquisition=()):
    nwbfile = NWBFile(session_description="d", identifier="i", session_start_time=START)
    for series in acquisition:
        nwbfile.add_acquisition(series)
    for table in tables:
        nwbfile.add_events_table(table)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwbfile)
    return path


@pytest.fixture(scope="module")
def events_nwb_path(tmp_path_factory):
    """3 s of samples, a table and a series of one name, and a table of bare times."""
    rows = [  # not in time order
        {"timestamp": 2.5, "annotation": "stop", "code": 2},
        {"timestamp": 0.5, "annotation": "go", "code": 1},
        {"timestamp": 1.25, "annotation": "cue", "code": 7},
    ]
    return _write(
        tmp_path_factory.mktemp("events") / "events.nwb",
        [
            _table("Task", rows, ["code"]),
            _table("Licks", [{"timestamp": 0.75}, {"timestamp": 2.0}]),
            _table("Marks", [{"timestamp": 1.0, "annotation": "new"}]),
        ],
        [
            TimeSeries(name="Signal", data=np.arange(300.0), unit="V", rate=100.0, starting_time=0.0),
            AnnotationSeries(name="Marks", data=["old", "older"], timestamps=[0.25, 2.25]),
        ],
    )


def _iterate(path, **kwargs):
    it = NWBAxisArrayIterator(NWBIteratorSettings(filepath=path, reference_clock=UNKNOWN, **kwargs))
    return list(it)


def _events(msgs, key):
    msgs = [m for m in msgs if m.key == key and m.data.size]
    return [(float(m.axes["time"].data[0]), m.data.tolist()[0]) for m in msgs]


def test_tables_and_annotations_are_all_discovered(events_nwb_path):
    """The name a series already answers to stays its own."""
    slicer = NWBSlicer(events_nwb_path, reference_clock=UNKNOWN)
    assert set(slicer.stream_names) == {"Task", "Licks", "Signal", "Marks", "events/Marks"}
    for key in ("Task", "Licks", "Marks", "events/Marks"):
        assert slicer.get_stream_info(key).is_event
    assert slicer.get_stream_info("Marks").dset[:].tolist() == ["old", "older"]
    assert slicer.get_stream_info("events/Marks").dset.tolist() == [["new"]]


@pytest.mark.parametrize("keys", [["Task"], ["Marks"], ["events/Marks"], ["Licks", "Signal"]])
def test_stream_keys_filter_tables(events_nwb_path, keys):
    slicer = NWBSlicer(events_nwb_path, reference_clock=UNKNOWN, stream_keys=keys)
    assert set(slicer.stream_names) == set(keys)


def test_columns_are_channels_and_rows_are_in_time_order(events_nwb_path):
    slicer = NWBSlicer(events_nwb_path, reference_clock=ReferenceClockType.SYSTEM)
    msg = slicer.read_by_time("Task", 0.0, 2.0)
    assert list(msg.axes["ch"].data) == ["code", "annotation"]
    assert msg.data.tolist() == [["1", "go"], ["7", "cue"]]
    np.testing.assert_allclose(msg.axes["time"].data, START.timestamp() + np.array([0.5, 1.25]))


@pytest.mark.parametrize("prefetch", [0, 2])
def test_the_iterator_interleaves_them_with_samples(events_nwb_path, prefetch):
    msgs = _iterate(events_nwb_path, chunk_dur=1.0, prefetch_chunks=prefetch)
    assert _events(msgs, "Task") == [(0.5, ["1", "go"]), (1.25, ["7", "cue"]), (2.5, ["2", "stop"])]
    assert _events(msgs, "events/Marks") == [(1.0, ["new"])]
    assert _events(msgs, "Marks") == [(0.25, "old"), (2.25, "older")]
    # Each event comes out with its own second of samples.
    chunk = -1
    for msg in (m for m in msgs if m.data.size):
        t = float(msg.axes["time"].offset if msg.key == "Signal" else msg.axes["time"].data[0])
        chunk = max(chunk, int(t))
        assert int(t) == chunk


def test_bare_times_still_send_a_message_each(events_nwb_path):
    """A table with no other column has no payload, and a message with none would be dropped."""
    assert _events(_iterate(events_nwb_path, stream_keys=["Licks"]), "Licks") == [(0.75, ["0.75"]), (2.0, ["2.0"])]


def test_the_clock_driven_reader_plays_and_loops_them(events_nwb_path):
    producer = NWBClockDrivenProducer(
        settings=NWBClockDrivenSettings(filepath=events_nwb_path, stream_key="Task", reference_clock=UNKNOWN, loop=True)
    )
    outs = [producer(AxisArray.LinearAxis(gain=0.5, offset=i * 0.5)) for i in range(12)]
    outs = [o for o in outs if o is not None and o.data.size]
    assert [o.data[0, 1] for o in outs] == ["go", "cue", "stop"] * 2
    np.testing.assert_allclose(np.concatenate([o.axes["time"].data for o in outs]), [0.5, 1.25, 2.5, 3.5, 4.25, 5.5])


def test_a_duration_extends_the_stop_time(tmp_path):
    rows = [{"timestamp": 1.0, "duration": 4.0}, {"timestamp": 2.0, "duration": np.nan}]
    path = _write(tmp_path / "dur.nwb", [_table("Stim", rows)])
    slicer = NWBSlicer(path, reference_clock=UNKNOWN)
    assert (slicer.start_time, slicer.stop_time) == (1.0, 5.0)
    assert (slicer.file_start, slicer.file_end) == (1.0, 2.0)
    assert slicer.read_by_time("Stim", 0.0, 9.0).data.tolist() == [["4.0"], ["nan"]]


def test_one_event_and_an_empty_table(tmp_path):
    path = _write(tmp_path / "one.nwb", [_table("One", [{"timestamp": 3.0, "annotation": "a"}]), _table("None", [])])
    assert NWBSlicer(path).stream_names == ["One"]
    assert _events(_iterate(path), "One") == [(3.0, ["a"])]


def test_a_column_without_one_value_per_event_is_left_out(tmp_path):
    rows = [
        {"timestamp": 1.0, "annotation": "a", "tags": ["x", "y"]},
        {"timestamp": 2.0, "annotation": "b", "tags": []},
    ]
    path = _write(tmp_path / "ragged.nwb", [_table("Ragged", rows, ["tags"], index=True)])
    msg = NWBSlicer(path, reference_clock=UNKNOWN).read_by_time("Ragged", 0.0, 9.0)
    assert list(msg.axes["ch"].data) == ["annotation"]
    assert msg.data.tolist() == [["a"], ["b"]]


def test_what_the_sink_writes_the_reader_plays(tmp_path):
    """Annotations land in ``/events``, on the same clock as the samples around them."""
    path = tmp_path / "sink.nwb"
    sink = NWBSinkConsumer(settings=NWBSinkSettings(filepath=path, inc_clock=UNKNOWN))
    for i in range(3):
        sink._process(
            AxisArray(
                np.zeros((100, 2)),
                dims=["time", "ch"],
                axes={"time": AxisArray.TimeAxis(fs=100.0, offset=i)},
                key="sig",
            )
        )
        sink.write_annotation("notes", timestamp=i + 0.5, data=f"é{i}")
    sink.close()

    slicer = NWBSlicer(path, reference_clock=UNKNOWN)
    assert set(slicer.stream_names) == {"sig", "notes"}
    assert _events(_iterate(path, chunk_dur=1.0), "notes") == [(0.5, ["é0"]), (1.5, ["é1"]), (2.5, ["é2"])]
