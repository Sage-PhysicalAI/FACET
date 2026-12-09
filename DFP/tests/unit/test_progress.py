import io

import pytest

from dfp.runner.progress import EpisodeProgress, LogProgress, make_progress


class TTYBuffer(io.StringIO):
    def isatty(self):
        return True


class BrokenStream:
    """A stderr-like stream whose every write/flush raises a broken pipe."""

    def write(self, *args):
        raise BrokenPipeError("broken pipe")

    def flush(self):
        raise BrokenPipeError("broken pipe")

    def isatty(self):
        return False


def test_auto_selects_tty_bar():
    progress = make_progress(
        "auto", total=2, shard_index=0, num_shards=1, stream=TTYBuffer()
    )
    assert progress.kind == "bar"


def test_auto_selects_non_tty_log():
    progress = make_progress(
        "auto", total=2, shard_index=0, num_shards=1, stream=io.StringIO()
    )
    assert progress.kind == "log"


def test_off_returns_noop():
    stream = io.StringIO()
    progress = make_progress("off", total=2, shard_index=0, num_shards=1, stream=stream)
    assert progress.kind == "off"
    progress.start()
    progress.update(EpisodeProgress("kept"))
    progress.finish()
    assert stream.getvalue() == ""


def test_invalid_progress_mode_rejected():
    with pytest.raises(ValueError, match="auto.*bar.*log.*off"):
        make_progress(
            "loud", total=1, shard_index=0, num_shards=1, stream=io.StringIO()
        )


def test_invalid_episode_progress_rejected():
    with pytest.raises(ValueError, match="status"):
        EpisodeProgress("unknown")


def test_log_records_include_shard_counts_and_statuses():
    stream = io.StringIO()
    times = iter([100.0, 110.0])
    progress = LogProgress(
        total=3,
        shard_index=11,
        num_shards=64,
        stream=stream,
        clock=lambda: next(times),
        background_heartbeat=False,
    )
    progress.start()
    progress.update(EpisodeProgress("kept"))
    progress.update(EpisodeProgress("filtered"))
    progress.finish()
    text = stream.getvalue()
    assert "state=start" in text
    assert "shard=12/64" in text
    assert "episodes=2/3" in text
    assert "kept=1" in text
    assert "filtered=1" in text
    assert "failed=0" in text
    assert "state=complete" in text


def test_log_progress_renders_sorted_numeric_context_fields():
    stream = io.StringIO()
    progress = LogProgress(
        total=1,
        shard_index=0,
        num_shards=1,
        stream=stream,
        context={"dataset_index": 47, "attempt": 2},
        background_heartbeat=False,
    )
    progress.start()
    progress.finish()
    lines = stream.getvalue().splitlines()
    # The context is appended so that the documented "dfp progress state=..."
    # prefix keeps matching for the parallel runs that supply one.
    assert lines[0].startswith("dfp progress state=start ")
    assert lines[0].endswith(" attempt=2 dataset_index=47")
    assert lines[-1].startswith("dfp progress state=complete ")
    assert lines[-1].endswith(" attempt=2 dataset_index=47")


def test_log_progress_without_context_keeps_existing_prefix():
    stream = io.StringIO()
    progress = LogProgress(
        total=0,
        shard_index=0,
        num_shards=1,
        stream=stream,
        background_heartbeat=False,
    )
    progress.start()
    progress.finish()
    assert stream.getvalue().splitlines()[0].startswith("dfp progress state=start ")


@pytest.mark.parametrize(
    ("context", "message"),
    [
        ({"": 1}, "invalid progress context key"),
        ({"with space": 1}, "invalid progress context key"),
        ({"attempt": True}, "progress context attempt must be an integer"),
        ({"attempt": "2"}, "progress context attempt must be an integer"),
    ],
)
def test_log_progress_rejects_invalid_context(context, message):
    with pytest.raises(ValueError, match=message):
        LogProgress(
            total=1,
            shard_index=0,
            num_shards=1,
            stream=io.StringIO(),
            context=context,
        )


def test_log_failure_is_not_successful_completion():
    stream = io.StringIO()
    progress = LogProgress(
        total=2,
        shard_index=0,
        num_shards=1,
        stream=stream,
        background_heartbeat=False,
    )
    progress.start()
    progress.update(EpisodeProgress("failed"))
    progress.fail()
    text = stream.getvalue()
    assert "state=failed" in text
    assert "state=complete" not in text


def test_empty_shard_finishes_without_division_error():
    stream = io.StringIO()
    progress = LogProgress(
        total=0,
        shard_index=3,
        num_shards=8,
        stream=stream,
        background_heartbeat=False,
    )
    progress.start()
    progress.finish()
    assert "episodes=0/0" in stream.getvalue()
    assert "percent=100.0" in stream.getvalue()


class RecordingProgress:
    kind = "log"

    def __init__(self, finish_check=None):
        self.finish_check = finish_check
        self.calls = []
        self.events = []

    @property
    def sink(self):
        return self.events.append

    def __enter__(self):
        self.calls.append("start")
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            if self.finish_check is not None:
                self.finish_check()
            self.calls.append("finish")
        else:
            self.calls.append(("fail", exc))
        return False


def test_run_shard_finishes_progress_after_complete_publication(tmp_path, monkeypatch):
    from dfp.config import load_run_config
    from dfp.runner import layout
    from dfp.runner.pipeline import run_shard
    from tests.support.golden import prepare_env

    env = prepare_env(tmp_path)
    cfg = load_run_config(str(env.run_yaml))
    created = {}

    def factory(mode, total, shard_index, num_shards, **kwargs):
        assert mode == "log"
        assert total == 9
        assert shard_index == 0
        assert num_shards == 1
        assert kwargs["context"] == {"dataset_index": 7}

        def complete_exists():
            assert len(list(env.out_root.rglob(layout.MANIFEST_NAME))) == 1

        created["progress"] = RecordingProgress(complete_exists)
        return created["progress"]

    monkeypatch.setattr("dfp.runner.pipeline.make_progress", factory)
    run_shard(
        cfg,
        output_root=env.out_root.parent,
        progress_mode="log",
        progress_context={"dataset_index": 7},
    )
    progress = created["progress"]
    assert progress.calls[0] == "start"
    assert progress.calls[-1] == "finish"
    assert len(progress.events) == 9


def test_run_shard_publication_failure_marks_progress_failed(tmp_path, monkeypatch):
    from dfp.config import load_run_config
    from dfp.io import results as io_results
    from dfp.runner import layout
    from dfp.runner.pipeline import run_shard
    from tests.support.golden import prepare_env

    env = prepare_env(tmp_path)
    cfg = load_run_config(str(env.run_yaml))
    progress = RecordingProgress()
    monkeypatch.setattr(
        "dfp.runner.pipeline.make_progress",
        lambda *args, **kwargs: progress,
    )

    real_write_json_atomic = io_results.write_json_atomic

    def fail_complete(path, obj, indent=True):
        if path.name == layout.MANIFEST_NAME:
            raise RuntimeError("publish failed")
        return real_write_json_atomic(path, obj, indent=indent)

    monkeypatch.setattr("dfp.io.results.write_json_atomic", fail_complete)
    with pytest.raises(RuntimeError, match="publish failed") as error:
        run_shard(cfg, output_root=env.out_root.parent, progress_mode="log")
    assert progress.calls[-1] == ("fail", error.value)
    assert "finish" not in progress.calls


def test_reporter_sink_exposure():
    bar = make_progress(
        "bar", total=2, shard_index=0, num_shards=1, stream=io.StringIO()
    )
    assert bar.sink == bar.update

    log = make_progress(
        "log", total=2, shard_index=0, num_shards=1, stream=io.StringIO()
    )
    assert log.sink == log.update
    assert log.background_heartbeat is True  # 默认开启内部发射定时器

    off = make_progress(
        "off", total=2, shard_index=0, num_shards=1, stream=io.StringIO()
    )
    assert off.sink is None


def test_log_background_timer_emits_running_line():
    import time

    stream = io.StringIO()
    progress = make_progress(
        "log", total=5, shard_index=0, num_shards=1, stream=stream, interval=0.02
    )
    assert progress.background_heartbeat is True
    progress.start()
    try:
        for _ in range(200):
            if "state=running" in stream.getvalue():
                break
            time.sleep(0.01)
    finally:
        progress.finish()
    assert "state=running" in stream.getvalue()


def test_log_emit_survives_broken_stderr_pipe():
    # A broken stderr pipe must never turn an already-committed shard into a
    # reported failure (finish() runs on the success path).
    progress = LogProgress(
        total=1,
        shard_index=0,
        num_shards=1,
        stream=BrokenStream(),
        background_heartbeat=False,
    )
    progress.start()
    progress.update(EpisodeProgress("kept"))
    progress.finish()  # must not raise


def test_make_progress_without_output_stream_reports_off(monkeypatch):
    import types

    # A detached process can have sys.stderr is None; make_progress must not
    # crash on stream.isatty() before any work is done.
    monkeypatch.setattr("dfp.runner.progress.sys", types.SimpleNamespace(stderr=None))
    progress = make_progress("auto", total=2, shard_index=0, num_shards=1)
    assert progress.kind == "off"
    progress.start()
    progress.update(EpisodeProgress("kept"))
    progress.finish()  # must not raise


def test_teardown_abandons_wedged_heartbeat_thread():
    # If the heartbeat thread is wedged (e.g. blocked writing to a stalled
    # stderr pipe), teardown must give up on it rather than join forever after
    # the shard's results are already on disk.
    progress = LogProgress(
        total=1,
        shard_index=0,
        num_shards=1,
        stream=io.StringIO(),
        background_heartbeat=False,
    )
    progress.start()

    class WedgedThread:
        def join(self, timeout=None):
            return None

        def is_alive(self):
            return True

    progress._thread = WedgedThread()
    emitted = []
    progress._emit = lambda *args, **kwargs: emitted.append(args)
    progress.finish()  # returns promptly; the terminal line is skipped
    assert emitted == []


@pytest.mark.parametrize("interval", [float("inf"), float("nan"), 0, -1.0])
def test_non_finite_or_non_positive_interval_rejected(interval):
    # `inf` used to pass the `> 0` check and then crash the heartbeat thread.
    with pytest.raises(ValueError, match="finite number > 0"):
        make_progress(
            "log", total=1, shard_index=0, num_shards=1, stream=io.StringIO(), interval=interval
        )
    with pytest.raises(ValueError, match="finite number > 0"):
        LogProgress(
            total=1, shard_index=0, num_shards=1, stream=io.StringIO(), interval=interval
        )
