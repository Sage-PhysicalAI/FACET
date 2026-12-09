import json

import pytest

from dfp.config.resolver import resolve_config
from dfp.io.results import read_jsonl
from dfp.runner.files import run_files
from tests.support.golden import prepare_env, run_direct


class CrashOnce:
    def __init__(self, sentinel):
        self.sentinel = sentinel

    def initialize(self):
        self._groups = []

    def __call__(self, item):
        import os
        from pathlib import Path
        from dfp.runner.pipeline import EpisodeOutcome

        sentinel = Path(self.sentinel)
        if item.relpath == "second" and not sentinel.exists():
            sentinel.write_text("crashed")
            os._exit(7)
        return [
            EpisodeOutcome(r.episode_index, "kept", [[0, r.length]], {}, {})
            for r in item.episode_rows
        ]


def test_worker_crash_preserves_completed_files_and_resume_changes_workers(tmp_path):
    from concurrent.futures.process import BrokenProcessPool
    from dfp.lerobot.meta import EpisodeRow
    from dfp.runner.files import execute_files, read_checkpoint, task_id
    from dfp.runner.work import WorkItem

    items = [
        WorkItem((0, i), name, (EpisodeRow(i, 0, i, i * 10, (i + 1) * 10, 10),))
        for i, name in enumerate(["first", "second"])
    ]
    fn = CrashOnce(str(tmp_path / "crash"))
    directory = tmp_path / "checkpoints"
    with pytest.raises(BrokenProcessPool):
        execute_files(fn, items, directory, "identity", ["cpu"])
    completed = directory / (task_id(items[0]) + ".json")
    timestamp = completed.stat().st_mtime_ns
    execute_files(fn, items, directory, "identity", ["0", "1"])
    assert completed.stat().st_mtime_ns == timestamp
    assert all(
        read_checkpoint(directory / (task_id(item) + ".json"), "identity", item)
        for item in items
    )


def test_file_queue_matches_serial_and_resumes_on_different_worker_count(tmp_path):
    env = prepare_env(tmp_path)
    expected = run_direct(env)
    cfg = resolve_config(str(env.run_yaml))
    work, output = tmp_path / "queue", tmp_path / "queue-output"
    actual = run_files(cfg, work_root=work, output_root=output, devices=["cpu"])
    assert read_jsonl(actual / "episodes.jsonl") == read_jsonl(
        expected / "episodes.jsonl"
    )
    assert read_jsonl(actual / "events.jsonl") == read_jsonl(expected / "events.jsonl")
    files = sorted((work / "synth_ds" / "files").glob("*.json"))
    assert len(files) == 2
    retained, interrupted = files
    timestamp = retained.stat().st_mtime_ns
    interrupted.write_text("{partial")
    # Numeric assignments exercise two spawned workers without requiring GPUs:
    # this fixture contains only CPU filters.
    run_files(cfg, work_root=work, output_root=output, devices=["0", "1"])
    assert retained.stat().st_mtime_ns == timestamp
    assert json.loads(interrupted.read_text())["sha256"]
    assert read_jsonl(actual / "episodes.jsonl") == read_jsonl(
        expected / "episodes.jsonl"
    )
    timestamps = [p.stat().st_mtime_ns for p in files]
    run_files(cfg, work_root=work, output_root=output, devices=["cpu"])
    assert timestamps == [p.stat().st_mtime_ns for p in files]


def test_file_queue_rejects_changed_configuration(tmp_path):
    env = prepare_env(tmp_path)
    cfg = resolve_config(str(env.run_yaml))
    work, output = tmp_path / "queue", tmp_path / "queue-output"
    run_files(cfg, work_root=work, output_root=output, devices=["cpu"])
    cfg = resolve_config(str(env.run_yaml), ["pipeline.trend_alignment.threshold=0.9"])
    with pytest.raises(ValueError, match="changed"):
        run_files(cfg, work_root=work, output_root=output, devices=["cpu"])
