import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import dfp.collection.processor as processor
from tests.support.confighelper import write_configs


def _entries():
    return [
        {
            "index": index,
            "relative_path": f"train/task_{index}/schema={index}",
            "root_uri": f"mys3:s3://bucket/collection/train/task_{index}/schema={index}",
            "dataset_name": f"schema={index}",
        }
        for index in range(3)
    ]


def _cfg(*, output_root: Path, name: str, num_shards: int = 1):
    return SimpleNamespace(
        partition={"num_shards": num_shards},
        execution={
            "output_root": str(output_root),
            "executor_kind": "pool",
            "workers": 2,
        },
        dataset={"name": name, "root_uri": "placeholder"},
    )


def _run_process_worklist(tmp_path, **overrides):
    config = tmp_path / "run.yaml"
    config.write_text("run", encoding="utf-8")
    kwargs = {
        "worklist": tmp_path / "worklist.json",
        "config": config,
        "output": (tmp_path / "mirror").resolve(),
        "index": None,
        "start_index": None,
        "dataset_workers": 1,
        "workers": 8,
        "progress": "off",
        "progress_interval": 2.5,
        **overrides,
    }
    return processor.process_worklist(**kwargs)


def test_select_entries_supports_all_index_and_start_index():
    entries = _entries()

    assert [
        e["index"]
        for e in processor.select_entries(entries, index=None, start_index=None)
    ] == [0, 1, 2]
    assert [
        e["index"] for e in processor.select_entries(entries, index=1, start_index=None)
    ] == [1]
    assert [
        e["index"] for e in processor.select_entries(entries, index=None, start_index=1)
    ] == [1, 2]


@pytest.mark.parametrize(
    ("index", "start_index"),
    [
        (0, 0),
        (True, None),
        (None, False),
        (-1, None),
        (None, -1),
        (3, None),
        (None, 3),
    ],
)
def test_select_entries_rejects_invalid_selectors(index, start_index):
    with pytest.raises(ValueError):
        processor.select_entries(_entries(), index=index, start_index=start_index)


@pytest.mark.parametrize(
    ("config", "output", "workers", "progress", "progress_interval"),
    [
        ("missing.yaml", "/tmp/output", 1, "off", 1.0),
        ("run.yaml", "relative-output", 1, "off", 1.0),
        ("run.yaml", "", 1, "off", 1.0),
        ("run.yaml", "/tmp/output", True, "off", 1.0),
        ("run.yaml", "/tmp/output", 0, "off", 1.0),
        ("run.yaml", "/tmp/output", 1, "invalid", 1.0),
        ("run.yaml", "/tmp/output", 1, "off", float("inf")),
        ("run.yaml", "/tmp/output", 1, "off", 0.0),
    ],
)
def test_process_entry_rejects_invalid_static_arguments(
    tmp_path, config, output, workers, progress, progress_interval
):
    config_path = tmp_path / config
    if config == "run.yaml":
        config_path.write_text("run", encoding="utf-8")
    run_calls = []

    with pytest.raises(ValueError):
        processor.process_entry(
            _entries()[0],
            config=config_path,
            output=Path(output),
            workers=workers,
            progress=progress,
            progress_interval=progress_interval,
            run=lambda *args, **kwargs: run_calls.append((args, kwargs)),
        )

    assert run_calls == []


def test_process_entry_rejects_multi_shard_config_before_running(tmp_path, monkeypatch):
    config = tmp_path / "run.yaml"
    config.write_text("run", encoding="utf-8")
    output = (tmp_path / "mirror").resolve()
    entry = _entries()[0]
    monkeypatch.setattr(
        processor,
        "load_run_config",
        lambda *args, **kwargs: _cfg(
            output_root=output / "train" / "task_0", name="schema=0", num_shards=2
        ),
    )
    run_calls = []

    with pytest.raises(ValueError, match="num_shards"):
        processor.process_entry(
            entry,
            config=config,
            output=output,
            workers=2,
            progress="off",
            progress_interval=1.0,
            run=lambda *args, **kwargs: run_calls.append((args, kwargs)),
        )

    assert run_calls == []


def test_process_entry_writes_final_output_directly(tmp_path):
    from dfp.collection.processor import process_entry

    calls = []

    def fake_run(cfg, **kwargs):
        calls.append(kwargs)
        return tmp_path / "out" / "sub" / "ds"

    entry = {
        "index": 0,
        "relative_path": "sub/ds",
        "root_uri": "/data/sub/ds",
        "dataset_name": "ds",
    }
    process_entry(
        entry,
        config=Path(write_configs(tmp_path / "cfg")),
        output=tmp_path / "out",
        workers=2,
        progress="off",
        progress_interval=60.0,
        run=fake_run,
    )
    assert calls[0]["output_root"] == (tmp_path / "out" / "sub").resolve()
    assert calls[0]["force"] is False


def test_multi_shard_config_reports_the_collection_specific_guard(tmp_path):
    """Breaks if a sharded config is rejected with an unusable --shard-index hint."""
    config = Path(write_configs(tmp_path / "config"))
    config.write_text(
        config.read_text(encoding="utf-8").replace("num_shards: 1", "num_shards: 2"),
        encoding="utf-8",
    )
    output = (tmp_path / "mirror").resolve()

    with pytest.raises(ValueError, match="partition.num_shards == 1"):
        processor.resolve_entry_config(
            {
                "index": 0,
                "relative_path": "train/task_0",
                "root_uri": "mys3:s3://bucket/collection/train/task_0",
                "dataset_name": "task_0",
            },
            config=config,
            output=output,
            workers=2,
        )


def test_process_entry_runs_with_resolved_collection_config(tmp_path, monkeypatch):
    config = tmp_path / "run.yaml"
    config.write_text("run", encoding="utf-8")
    output = (tmp_path / "mirror").resolve()
    entry = _entries()[0]
    observed = {}
    run_calls = []

    def fake_load(path, dotlist, shard_index, executor_kind, workers):
        observed.update(
            path=path,
            dotlist=dotlist,
            shard_index=shard_index,
            executor_kind=executor_kind,
            workers=workers,
        )
        cfg = _cfg(output_root=output / "train" / "task_0", name="schema=0")
        cfg.dataset["root_uri"] = entry["root_uri"]
        return cfg

    def run(cfg, **kwargs):
        run_calls.append((cfg, kwargs))
        return output / "train" / "task_0" / "schema=0"

    monkeypatch.setattr(processor, "load_run_config", fake_load)

    processor.process_entry(
        entry,
        config=config,
        output=output,
        workers=3,
        progress="log",
        progress_interval=2.5,
        run=run,
    )
    assert len(run_calls) == 1
    ran_cfg, kwargs = run_calls[0]
    assert ran_cfg.dataset["root_uri"] == entry["root_uri"]
    assert kwargs == {
        "output_root": output / "train" / "task_0",
        "force": False,
        "progress_mode": "log",
        "progress_interval": 2.5,
        "progress_context": {"dataset_index": entry["index"]},
    }
    assert observed == {
        "path": str(config),
        "dotlist": [
            f"dataset.name={json.dumps('schema=0')}",
            f"dataset.root_uri={json.dumps(entry['root_uri'])}",
        ],
        "shard_index": 0,
        "executor_kind": "pool",
        "workers": 3,
    }


def test_process_entry_forwards_force_to_run(tmp_path, monkeypatch):
    """Breaks if force stops reaching run once it no longer lives in cfg."""
    config = tmp_path / "run.yaml"
    config.write_text("run", encoding="utf-8")
    output = (tmp_path / "mirror").resolve()
    monkeypatch.setattr(
        processor,
        "load_run_config",
        lambda *args, **kwargs: _cfg(
            output_root=output / "train" / "task_0", name="schema=0"
        ),
    )
    run_calls = []

    processor.process_entry(
        _entries()[0],
        config=config,
        output=output,
        workers=1,
        progress="off",
        progress_interval=1.0,
        force=True,
        run=lambda cfg, **kwargs: run_calls.append(kwargs),
    )

    assert run_calls == [
        {
            "output_root": output / "train" / "task_0",
            "force": True,
            "progress_mode": "off",
            "progress_interval": 1.0,
            "progress_context": {"dataset_index": 0},
        }
    ]


@pytest.mark.parametrize("dataset_name", ["true", "123", "null", "on", "1e3"])
def test_process_entry_preserves_scalar_like_collection_values_as_strings(
    tmp_path, dataset_name
):
    config = Path(write_configs(tmp_path / "config"))
    output = (tmp_path / 'mirror"quoted').resolve()
    relative_path = f"train/{dataset_name}"
    root_uri = f'mys3:s3://bucket/root/"quoted"/{relative_path}'
    entry = {
        "index": 0,
        "relative_path": relative_path,
        "root_uri": root_uri,
        "dataset_name": dataset_name,
    }
    observed = {}

    def run(cfg, **kwargs):
        observed["output_root"] = kwargs["output_root"]
        observed["force"] = kwargs["force"]
        observed["dataset_name"] = cfg.dataset["name"]
        observed["root_uri"] = cfg.dataset["root_uri"]
        observed["progress_context"] = kwargs["progress_context"]

    processor.process_entry(
        entry,
        config=config,
        output=output,
        workers=1,
        progress="off",
        progress_interval=1.0,
        run=run,
    )
    assert observed == {
        "output_root": (output / "train").resolve(),
        "force": False,
        "dataset_name": dataset_name,
        "root_uri": root_uri,
        "progress_context": {"dataset_index": 0},
    }


def test_process_entry_propagates_run_failure(tmp_path, monkeypatch):
    config = tmp_path / "run.yaml"
    config.write_text("run", encoding="utf-8")
    output = (tmp_path / "mirror").resolve()
    monkeypatch.setattr(
        processor,
        "load_run_config",
        lambda *args, **kwargs: _cfg(
            output_root=output / "train" / "task_0", name="schema=0"
        ),
    )

    with pytest.raises(OSError, match="run failed"):
        processor.process_entry(
            _entries()[0],
            config=config,
            output=output,
            workers=1,
            progress="off",
            progress_interval=1.0,
            run=lambda *args, **kwargs: (_ for _ in ()).throw(OSError("run failed")),
        )


def test_process_worklist_preflights_first_selected_entry_before_runs(
    tmp_path, monkeypatch
):
    entries = _entries()
    monkeypatch.setattr(processor, "load_worklist", lambda path: {"datasets": entries})

    def reject_sharded(*_args, **_kwargs):
        raise ValueError("collection processing requires partition.num_shards == 1")

    monkeypatch.setattr(processor, "resolve_entry_config", reject_sharded)
    process_calls = []
    monkeypatch.setattr(
        processor,
        "process_entry",
        lambda *args, **kwargs: process_calls.append((args, kwargs)),
    )

    with pytest.raises(ValueError, match="num_shards"):
        _run_process_worklist(tmp_path, workers=1, progress_interval=1.0)

    assert process_calls == []


def _patch_valid_worklist_preflight(monkeypatch, entries, output):
    monkeypatch.setattr(processor, "load_worklist", lambda _path: {"datasets": entries})
    monkeypatch.setattr(
        processor,
        "resolve_entry_config",
        lambda *_args, **_kwargs: (_cfg(output_root=output, name="schema=0"), output),
    )


@pytest.mark.parametrize("progress", ["auto", "bar"])
def test_process_worklist_one_dataset_worker_isolates_and_keeps_progress_mode(
    tmp_path, monkeypatch, progress
):
    """Breaks if one dataset worker loses process isolation or its interactive bar."""
    output = (tmp_path / "mirror").resolve()
    entries = _entries()
    _patch_valid_worklist_preflight(monkeypatch, entries, output)
    calls = []
    monkeypatch.setattr(
        processor,
        "process_entry",
        lambda *_args, **_kwargs: pytest.fail("datasets must run in a supervisor"),
    )
    monkeypatch.setattr(
        processor,
        "process_entries_parallel",
        lambda selected, **kwargs: calls.append((selected, kwargs)) or 0,
    )

    assert _run_process_worklist(tmp_path, progress=progress) == 0
    assert calls == [
        (
            entries,
            {
                "work": processor._process_spec,
                "config": tmp_path / "run.yaml",
                "output": output,
                "dataset_workers": 1,
                "workers": 8,
                "progress": progress,
                "progress_interval": 2.5,
                "force": False,
            },
        )
    ]


def test_process_worklist_parallel_dispatches_exact_selected_inputs(
    tmp_path, monkeypatch
):
    """Breaks if parallel dispatch loses selection or confuses concurrency levels."""
    output = (tmp_path / "mirror").resolve()
    entries = _entries()
    _patch_valid_worklist_preflight(monkeypatch, entries, output)
    calls = []

    def fake_parallel(selected, **kwargs):
        calls.append((selected, kwargs))
        return 1

    monkeypatch.setattr(processor, "process_entries_parallel", fake_parallel)

    assert _run_process_worklist(tmp_path, start_index=1, dataset_workers=14) == 1
    assert calls == [
        (
            entries[1:],
            {
                "work": processor._process_spec,
                "config": tmp_path / "run.yaml",
                "output": output,
                "dataset_workers": 14,
                "workers": 8,
                "progress": "off",
                "progress_interval": 2.5,
                "force": False,
            },
        )
    ]


def test_process_worklist_forwards_force_to_scheduler(tmp_path, monkeypatch):
    """Breaks if force is dropped between process_worklist and the scheduler."""
    output = (tmp_path / "mirror").resolve()
    entries = _entries()
    _patch_valid_worklist_preflight(monkeypatch, entries, output)
    calls = []
    monkeypatch.setattr(
        processor,
        "process_entries_parallel",
        lambda selected, **kwargs: calls.append(kwargs) or 0,
    )

    assert _run_process_worklist(tmp_path, force=True) == 0
    assert calls[0]["force"] is True


def test_process_worklist_single_index_keeps_interactive_progress(
    tmp_path, monkeypatch
):
    """Breaks if a lone dataset is denied the bar only one supervisor can own."""
    output = (tmp_path / "mirror").resolve()
    entries = _entries()
    _patch_valid_worklist_preflight(monkeypatch, entries, output)
    calls = []
    monkeypatch.setattr(
        processor,
        "process_entries_parallel",
        lambda selected, **kwargs: calls.append((selected, kwargs)) or 0,
    )

    assert (
        _run_process_worklist(tmp_path, index=1, dataset_workers=14, progress="bar")
        == 0
    )
    assert [selected for selected, _kwargs in calls] == [[entries[1]]]
    assert calls[0][1]["progress"] == "bar"


@pytest.mark.parametrize("dataset_workers", [0, -1, True, 1.5])
def test_process_worklist_rejects_invalid_dataset_workers(
    tmp_path, monkeypatch, dataset_workers
):
    """Breaks if invalid dataset concurrency reaches a processing backend."""
    output = (tmp_path / "mirror").resolve()
    _patch_valid_worklist_preflight(monkeypatch, _entries(), output)

    with pytest.raises(ValueError, match="dataset_workers"):
        _run_process_worklist(tmp_path, dataset_workers=dataset_workers)


@pytest.mark.parametrize(
    ("requested_progress", "scheduled_progress"),
    [("auto", "log"), ("log", "log"), ("off", "off")],
)
def test_process_worklist_normalizes_parallel_progress(
    tmp_path, monkeypatch, requested_progress, scheduled_progress
):
    """Breaks if parallel supervisors receive an unsafe or changed progress mode."""
    output = (tmp_path / "mirror").resolve()
    entries = _entries()
    _patch_valid_worklist_preflight(monkeypatch, entries, output)
    received = []

    def fake_parallel(_entries, **kwargs):
        received.append(kwargs["progress"])
        return 0

    monkeypatch.setattr(processor, "process_entries_parallel", fake_parallel)

    assert (
        _run_process_worklist(tmp_path, dataset_workers=2, progress=requested_progress)
        == 0
    )
    assert received == [scheduled_progress]


def test_process_worklist_rejects_parallel_bar_before_scheduler_invocation(
    tmp_path, monkeypatch
):
    """Breaks if interactive bars are allowed to corrupt parallel output."""
    output = (tmp_path / "mirror").resolve()
    _patch_valid_worklist_preflight(monkeypatch, _entries(), output)
    calls = []
    monkeypatch.setattr(
        processor,
        "process_entries_parallel",
        lambda *_args, **_kwargs: calls.append(True),
    )

    with pytest.raises(ValueError, match="bar"):
        _run_process_worklist(tmp_path, dataset_workers=2, progress="bar")

    assert calls == []


def _build_real_worklist(tmp_path):
    """Two real, tiny v3 datasets plus a validated worklist pointing at them.

    Unlike every other test in this module, nothing here is mocked: this
    exercises process_worklist -> the real scheduler (real spawned supervisor
    subprocesses) -> process_entry -> the real run_shard, end to end.
    """
    from dfp.collection.worklist import write_worklist
    from dfp.storage import canonicalize_root_uri, join_root_uri
    from tests.support.confighelper import write_configs
    from tests.support.v3fixture import build_v3_dataset, simple_episode

    collection_root = tmp_path / "collection"
    names = ["task_0", "task_1"]
    total_episodes = 2
    episode_frames = 30
    total_frames = total_episodes * episode_frames
    for position, name in enumerate(names):
        episodes = [
            simple_episode(i, T=episode_frames, seed=100 * position + i)
            for i in range(total_episodes)
        ]
        build_v3_dataset(collection_root / "train" / name, episodes)

    root_uri = canonicalize_root_uri(str(collection_root))
    datasets = [
        {
            "index": position,
            "relative_path": f"train/{name}",
            "root_uri": join_root_uri(root_uri, f"train/{name}"),
            "dataset_name": name,
            "total_episodes": total_episodes,
            "total_frames": total_frames,
        }
        for position, name in enumerate(names)
    ]
    worklist_path = tmp_path / "worklist.json"
    write_worklist(
        worklist_path,
        {
            "format_version": 1,
            "root_uri": root_uri,
            "discovery": {
                "discovered_v3": len(datasets),
                "skipped_v2": 0,
                "skipped_other_versions": 0,
                "skipped_missing_info": 0,
                "skipped_invalid_info": 0,
                "skipped_unportable_names": 0,
            },
            "datasets": datasets,
        },
    )
    config_path = Path(write_configs(tmp_path / "cfg"))
    return worklist_path, config_path, names


def test_collection_rerun_skips_already_finished_datasets(tmp_path):
    """End-to-end (no mocks): a collection rerun skips finished datasets.

    Spec Sec9's "collection 重跑自动跳过已完成数据集" coverage: this is the
    behavior that lets an interrupted 842-dataset run be resumed by simply
    rerunning the same ``collection process`` command (spec Sec5.3).
    """
    worklist_path, config_path, names = _build_real_worklist(tmp_path)
    output = (tmp_path / "mirror").resolve()

    def _run():
        return processor.process_worklist(
            worklist=worklist_path,
            config=config_path,
            output=output,
            index=None,
            start_index=None,
            dataset_workers=1,
            workers=1,
            progress="off",
            progress_interval=60.0,
            force=False,
        )

    assert _run() == 0
    result_dirs = [output / "train" / name for name in names]
    for result_dir in result_dirs:
        assert (result_dir / "manifest.json").is_file()
    first_mtimes = [
        (result_dir / "episodes.jsonl").stat().st_mtime_ns for result_dir in result_dirs
    ]

    # Rerunning the identical command must skip both already-finished
    # datasets rather than recomputing or erroring.
    assert _run() == 0
    second_mtimes = [
        (result_dir / "episodes.jsonl").stat().st_mtime_ns for result_dir in result_dirs
    ]
    assert second_mtimes == first_mtimes
