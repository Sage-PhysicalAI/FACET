import pytest
import os
from types import SimpleNamespace

from dfp.runner.executor import PoolExecutor, SerialExecutor, make_executor
from dfp.runner.partition import partition_items
from dfp.runner.pipeline import EpisodeOutcome, process_work_item
from dfp.runner.progress import EpisodeProgress


class Item:
    def __init__(self, relpath):
        self.relpath = relpath


def test_partition_round_robin_deterministic():
    items = [Item(p) for p in ["data/b.parquet", "data/a.parquet", "data/c.parquet"]]
    # Sorted order is a,b,c, so shard 0 receives a,c and shard 1 receives b.
    s0 = partition_items(items, 0, 2)
    s1 = partition_items(items, 1, 2)
    assert [i.relpath for i in s0] == ["data/a.parquet", "data/c.parquet"]
    assert [i.relpath for i in s1] == ["data/b.parquet"]


def test_partition_single_shard_identity():
    items = [Item(p) for p in ["data/b", "data/a"]]
    assert [i.relpath for i in partition_items(items, 0, 1)] == ["data/a", "data/b"]


def _square(x):
    return x * x


def test_serial_and_pool_equivalent():
    items = list(range(20))
    serial = SerialExecutor().map(_square, items)
    pool = PoolExecutor(workers=4).map(_square, items)
    assert serial == pool == [x * x for x in items]


def _maybe_raise(x):
    if x == 3:
        raise RuntimeError("boom")
    return x


def test_executor_exceptions_propagate():
    # Executor failures propagate instead of becoming result entries.
    with pytest.raises(RuntimeError, match="boom"):
        SerialExecutor().map(_maybe_raise, [1, 2, 3, 4])
    with pytest.raises(RuntimeError, match="boom"):
        PoolExecutor(workers=2).map(_maybe_raise, [1, 2, 3, 4])


def test_pool_unpicklable_fn_propagates():
    # Pickling failures are infrastructure errors and must propagate.
    with pytest.raises(Exception):
        PoolExecutor(workers=2).map(lambda x: x, [1])


def test_make_executor():
    assert isinstance(make_executor("serial", 1), SerialExecutor)
    assert isinstance(make_executor("pool", 2), PoolExecutor)
    with pytest.raises(ValueError):
        make_executor("ray", 1)


class _InitializeOnce:
    def __init__(self):
        self.initialize_count = 0

    def initialize(self):
        self.initialize_count += 1

    def __call__(self, value):
        return os.getpid(), self.initialize_count, value


class ReportingCallable:
    def __init__(self):
        self.sink = None

    def set_progress_sink(self, sink):
        self.sink = sink

    def __call__(self, value):
        if self.sink is not None:
            self.sink(EpisodeProgress("kept"))
        return value * value


def test_callable_context_initialized_once_per_executor_worker():
    serial_fn = _InitializeOnce()
    serial_executor = SerialExecutor()
    serial_executor.validate(serial_fn, range(4))
    serial = serial_executor.map(serial_fn, range(4))
    assert all(count == 1 for _, count, _ in serial)

    pool = PoolExecutor(workers=2).map(_InitializeOnce(), range(20))
    assert all(count == 1 for _, count, _ in pool)
    assert 1 <= len({pid for pid, _, _ in pool}) <= 2


@pytest.mark.parametrize(
    "executor",
    [SerialExecutor(), PoolExecutor(workers=2)],
)
def test_executor_reports_progress_without_reordering(executor):
    events = []
    result = executor.map(
        ReportingCallable(),
        list(range(20)),
        progress_callback=events.append,
    )
    assert result == [value * value for value in range(20)]
    # Every item's event must reach the parent exactly once (no loss/dup across
    # the pool IPC boundary); ordering of results is asserted above.
    assert len(events) == 20
    assert all(event.status == "kept" for event in events)


def test_pool_without_progress_does_not_create_queue(monkeypatch):
    monkeypatch.setattr(
        "dfp.runner.executor.multiprocessing.Queue",
        lambda: pytest.fail("progress queue should not be created"),
    )
    assert PoolExecutor(workers=1).map(_square, [2]) == [4]


def test_pool_rejects_invalid_bounds():
    for workers in (0, True, 1.5):
        with pytest.raises(ValueError, match="workers"):
            PoolExecutor(workers=workers)
    for max_in_flight in (-1, 0, True, 1.5):
        with pytest.raises(ValueError, match="max_in_flight"):
            PoolExecutor(workers=1, max_in_flight=max_in_flight)


def test_process_work_item_reports_each_final_episode_status(monkeypatch):
    from dfp.lerobot.reader import EpisodeReadError

    rows = tuple(
        SimpleNamespace(
            episode_index=index,
            length=10,
            dataset_from_index=index * 10,
            dataset_to_index=(index + 1) * 10,
        )
        for index in range(4)
    )
    item = SimpleNamespace(relpath="data/file.parquet", episode_rows=rows)
    episodes = {
        0: SimpleNamespace(index=0),
        1: SimpleNamespace(index=1),
        2: SimpleNamespace(index=2),
        3: EpisodeReadError("unreadable"),
    }

    monkeypatch.setattr(
        "dfp.runner.pipeline.read_file_episodes",
        lambda *args, **kwargs: episodes,
    )

    def fake_evaluate(episode, *args, **kwargs):
        if episode.index == 2:
            raise RuntimeError("evaluation failed")
        status = "kept" if episode.index == 0 else "filtered"
        return EpisodeOutcome(
            episode_index=episode.index,
            status=status,
            keep_segments=[[0, 10]] if status == "kept" else [],
            stages={},
            preprocess={},
        )

    monkeypatch.setattr("dfp.runner.pipeline.evaluate_episode", fake_evaluate)
    events = []
    outcomes = process_work_item(
        item,
        storage=object(),
        meta=object(),
        specs={},
        layouts={},
        groups=[],
        min_slice_frames=1,
        progress_reporter=events.append,
    )

    assert [outcome.status for outcome in outcomes] == [
        "kept",
        "filtered",
        "failed",
        "failed",
    ]
    assert [event.status for event in events] == [
        "kept",
        "filtered",
        "failed",
        "failed",
    ]


def test_work_fn_with_resolved_groups_is_pickle_safe(tmp_path):
    import pickle

    from dfp.config import resolve_config
    from dfp.runner.pipeline import _WorkFn
    from tests.support.confighelper import write_configs

    cfg = resolve_config(write_configs(tmp_path))
    fn = _WorkFn(
        cfg.dataset["root_uri"],
        object(),
        cfg.dataset["signals"],
        {},
        cfg.groups,
        cfg.min_slice_frames,
    )
    restored = pickle.loads(pickle.dumps(fn))
    assert restored.group_cfgs == cfg.groups
    assert restored.min_slice_frames == 1
    assert restored._groups is None


def test_drain_progress_survives_failing_callback():
    import queue as queue_mod

    from dfp.runner.executor import _drain_progress

    # A failing progress callback (e.g. a broken stderr pipe) must not kill the
    # drain loop: it has to keep consuming until the sentinel, or pool workers
    # would block on a full queue during shutdown and hang the shard.
    q = queue_mod.Queue()
    seen = []

    def callback(event):
        seen.append(event)
        raise BrokenPipeError("broken pipe")

    q.put("a")
    q.put("b")
    q.put(None)
    _drain_progress(q, callback)  # must return, not raise
    assert seen == ["a", "b"]
