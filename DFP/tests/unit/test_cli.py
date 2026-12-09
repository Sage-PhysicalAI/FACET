import json
from pathlib import Path

import pytest

from dfp.cli import build_parser, main, parse_episode_list
from dfp.runner.progress import DEFAULT_INTERVAL

from tests.support.confighelper import write_configs
from tests.support.v3fixture import build_v3_dataset, simple_episode


@pytest.fixture()
def env(tmp_path):
    ds_root = tmp_path / "dataset"
    ds_root.mkdir()
    build_v3_dataset(ds_root, [simple_episode(i, T=60) for i in range(2)])
    run_yaml = Path(write_configs(tmp_path / "cfg"))
    ds = tmp_path / "cfg" / "datasets" / "ds.yaml"
    ds.write_text(ds.read_text().replace("/nonexistent/synth_ds", str(ds_root)))
    run_yaml.write_text(run_yaml.read_text().replace("/tmp/out", str(tmp_path / "out")))
    return run_yaml, tmp_path / "out"


def test_run_then_aggregate_via_cli(env):
    run_yaml, out_root = env
    work = out_root.parent / "work"
    assert (
        main(
            [
                "run",
                "--config",
                str(run_yaml),
                "--work",
                str(work),
                "--shard-index",
                "0",
            ]
        )
        == 0
    )
    assert main(["aggregate", "--work", str(work), "--output", str(out_root)]) == 0
    manifest = json.loads((out_root / "synth_ds" / "manifest.json").read_text())
    assert manifest["partition"]["complete"] is True


def test_run_dotlist_override(env):
    run_yaml, out_root = env
    assert (
        main(
            [
                "run",
                "--config",
                str(run_yaml),
                "--output",
                str(out_root),
                "pipeline.trend_alignment.threshold=0.7",
            ]
        )
        == 0
    )


def test_run_progress_default_and_explicit_modes(monkeypatch, env):
    run_yaml, out_root = env
    seen = []

    def fake_run(
        cfg,
        *,
        output_root=None,
        work_root=None,
        shard_index=None,
        force=False,
        progress_mode="off",
        progress_interval=60.0,
    ):
        seen.append((progress_mode, progress_interval))
        return Path("/tmp/shard")

    monkeypatch.setattr("dfp.runner.pipeline.run_shard", fake_run)
    assert main(["run", "--config", str(run_yaml), "--output", str(out_root)]) == 0
    assert seen.pop() == ("auto", 60.0)
    for mode in ("bar", "log", "off"):
        assert (
            main(
                [
                    "run",
                    "--config",
                    str(run_yaml),
                    "--output",
                    str(out_root),
                    "--progress",
                    mode,
                ]
            )
            == 0
        )
        assert seen.pop() == (mode, 60.0)
    assert (
        main(
            [
                "run",
                "--config",
                str(run_yaml),
                "--output",
                str(out_root),
                "--progress-interval",
                "5",
            ]
        )
        == 0
    )
    assert seen.pop() == ("auto", 5.0)


def test_invalid_progress_mode_is_cli_usage_error():
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(
            ["run", "--config", "run.yaml", "--progress", "noisy"]
        )
    assert error.value.code == 2


def test_collection_discover_parses_nested_arguments():
    """Breaks if collection discover is not a required nested command."""
    args = build_parser().parse_args(
        [
            "collection",
            "discover",
            "--root-uri",
            "/datasets",
            "--output",
            "/tmp/worklist.json",
        ]
    )

    assert (args.command, args.collection_command) == ("collection", "discover")
    assert args.root_uri == "/datasets"
    assert args.output == Path("/tmp/worklist.json")
    assert args.force is False


def test_collection_process_parses_required_arguments_and_defaults():
    """Breaks if process defaults or its typed options drift from the CLI contract."""
    args = build_parser().parse_args(
        [
            "collection",
            "process",
            "--worklist",
            "/tmp/worklist.json",
            "--config",
            "/tmp/run.yaml",
            "--output",
            "/tmp/results",
        ]
    )

    assert (args.command, args.collection_command) == ("collection", "process")
    assert args.worklist == Path("/tmp/worklist.json")
    assert args.config == Path("/tmp/run.yaml")
    assert args.output == Path("/tmp/results")
    assert args.index is None
    assert args.start_index is None
    assert args.dataset_workers == 1
    assert args.workers == 8
    assert args.progress == "log"
    assert args.progress_interval == DEFAULT_INTERVAL


def test_collection_process_parses_dataset_workers_independently_of_episode_workers():
    """Breaks if dataset concurrency overwrites or inherits episode concurrency."""
    args = build_parser().parse_args(
        [
            "collection",
            "process",
            "--worklist",
            "worklist.json",
            "--config",
            "run.yaml",
            "--output",
            "/tmp/out",
            "--dataset-workers",
            "14",
        ]
    )

    assert args.dataset_workers == 14
    assert args.workers == 8


@pytest.mark.parametrize(
    "argv",
    [
        ["collection"],
        ["collection", "discover", "--root-uri", "/datasets"],
        ["collection", "process", "--worklist", "/tmp/worklist.json"],
        [
            "collection",
            "process",
            "--worklist",
            "/tmp/worklist.json",
            "--config",
            "/tmp/run.yaml",
            "--output",
            "/tmp/results",
            "--index",
            "0",
            "--start-index",
            "1",
        ],
    ],
)
def test_collection_rejects_missing_or_conflicting_required_arguments(argv):
    """Breaks if argparse permits incomplete collection invocations."""
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(argv)
    assert error.value.code == 2


def test_collection_discover_dispatches_and_reports_counts(monkeypatch, capsys):
    """Breaks if discover does not forward its complete command contract."""
    import dfp.collection.discovery as discovery

    calls = []

    def fake_discover(root_uri, output, *, force):
        calls.append((root_uri, output, force))
        return {
            "discovery": {
                "discovered_v3": 3,
                "skipped_v2": 2,
                "skipped_other_versions": 1,
                "skipped_missing_info": 4,
                "skipped_invalid_info": 6,
                "skipped_unportable_names": 5,
            }
        }

    monkeypatch.setattr(discovery, "discover_to_worklist", fake_discover)

    assert (
        main(
            [
                "collection",
                "discover",
                "--root-uri",
                "/datasets",
                "--output",
                "/tmp/worklist.json",
                "--force",
            ]
        )
        == 0
    )
    assert calls == [("/datasets", Path("/tmp/worklist.json"), True)]
    out = capsys.readouterr().out
    assert "discovered=3" in out
    assert "skipped=18" in out
    assert "missing_info=4" in out
    assert "invalid_info=6" in out
    assert "unportable_names=5" in out


def test_collection_process_dispatches_and_returns_processor_status(monkeypatch):
    """Breaks if process loses an option or normalizes its nonzero status."""
    import dfp.collection.processor as processor

    calls = []

    def fake_process(**kwargs):
        calls.append(kwargs)
        return 1

    monkeypatch.setattr(processor, "process_worklist", fake_process)

    assert (
        main(
            [
                "collection",
                "process",
                "--worklist",
                "/tmp/worklist.json",
                "--config",
                "/tmp/run.yaml",
                "--output",
                "/tmp/results",
                "--start-index",
                "2",
                "--dataset-workers",
                "14",
                "--workers",
                "3",
                "--progress",
                "off",
                "--progress-interval",
                "2.5",
            ]
        )
        == 1
    )
    assert calls == [
        {
            "worklist": Path("/tmp/worklist.json"),
            "config": Path("/tmp/run.yaml"),
            "output": Path("/tmp/results"),
            "index": None,
            "start_index": 2,
            "dataset_workers": 14,
            "workers": 3,
            "progress": "off",
            "progress_interval": 2.5,
            "force": False,
        }
    ]


@pytest.mark.parametrize("command", ["discover", "process"])
def test_collection_handler_errors_are_redacted(command, monkeypatch, capsys):
    """Breaks if collection handlers bypass the CLI's shared redaction boundary."""
    if command == "discover":
        import dfp.collection.discovery as discovery

        monkeypatch.setattr(
            discovery,
            "discover_to_worklist",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("aws_secret_access_key=TOP")
            ),
        )
        argv = [
            "collection",
            "discover",
            "--root-uri",
            "/datasets",
            "--output",
            "/tmp/worklist.json",
        ]
    else:
        import dfp.collection.processor as processor

        monkeypatch.setattr(
            processor,
            "process_worklist",
            lambda **_kwargs: (_ for _ in ()).throw(
                RuntimeError("aws_secret_access_key=TOP")
            ),
        )
        argv = [
            "collection",
            "process",
            "--worklist",
            "/tmp/worklist.json",
            "--config",
            "/tmp/run.yaml",
            "--output",
            "/tmp/results",
        ]

    assert main(argv) == 1
    err = capsys.readouterr().err
    assert "<redacted>" in err
    assert "TOP" not in err


def test_shard_index_required_when_sharded(env):
    run_yaml, out_root = env
    work = out_root.parent / "work"
    assert (
        main(
            [
                "run",
                "--config",
                str(run_yaml),
                "--work",
                str(work),
                "partition.num_shards=2",
            ]
        )
        != 0
    )


def test_output_mode_on_a_sharded_config_names_the_real_problem(env, capsys):
    """Not "--shard-index is required", which sends the operator the wrong way."""
    run_yaml, out_root = env
    assert (
        main(
            [
                "run",
                "--config",
                str(run_yaml),
                "--output",
                str(out_root.parent),
                "partition.num_shards=2",
            ]
        )
        != 0
    )
    err = capsys.readouterr().err
    assert "requires partition.num_shards == 1" in err
    assert "shard_index is required" not in err


def test_output_mode_ignores_shard_index_as_documented(env):
    # docs/reference/cli.md states --shard-index is ignored in --output mode.
    run_yaml, out_root = env
    assert (
        main(["run", "--config", str(run_yaml), "--output", str(out_root.parent)]) == 0
    )
    assert (
        main(
            [
                "run",
                "--config",
                str(run_yaml),
                "--output",
                str(out_root.parent),
                "--shard-index",
                "3",
                "--force",
            ]
        )
        == 0
    )


def test_sharded_cli_chain(env):
    # The command sequence emitted by the Slurm template must run end to end.
    run_yaml, out_root = env
    work = out_root.parent / "work"
    assert (
        main(
            [
                "run",
                "--config",
                str(run_yaml),
                "--work",
                str(work),
                "partition.num_shards=2",
                "--shard-index",
                "0",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "run",
                "--config",
                str(run_yaml),
                "--work",
                str(work),
                "partition.num_shards=2",
                "--shard-index",
                "1",
            ]
        )
        == 0
    )
    assert main(["aggregate", "--work", str(work), "--output", str(out_root)]) == 0


def test_inspect_prints_layout_and_effective(env, capsys):
    run_yaml, _ = env
    assert main(["inspect", "--config", str(run_yaml)]) == 0
    out = capsys.readouterr().out
    assert "joint_0.pos" in out
    assert "threshold" in out and "0.65" in out


def test_inspect_prints_group_then_sorted_stages(env, capsys):
    run_yaml, _ = env
    assert main(["inspect", "--config", str(run_yaml)]) == 0
    lines = capsys.readouterr().out.splitlines()
    group_line = lines.index("group default:")
    stage_lines = [
        line.strip() for line in lines[group_line + 1 :] if line.startswith("  stage ")
    ]
    assert stage_lines == [
        "stage motionless (MotionlessTrimFilter):",
        "stage sudden_change (SuddenChangeFilter):",
        "stage trend_alignment (TrendAlignmentFilter):",
    ]


def test_cli_redacts_quoted_and_composite_credentials(env, monkeypatch, capsys):
    import dfp.config as config

    def fail(*_args, **_kwargs):
        raise RuntimeError("aws_secret_access_key=TOP {'token': 'SECOND'}")

    monkeypatch.setattr(config, "resolve_config", fail)
    run_yaml, _ = env
    assert main(["inspect", "--config", str(run_yaml)]) == 1
    err = capsys.readouterr().err
    assert "TOP" not in err and "SECOND" not in err
    assert "<redacted>" in err


def test_diagnose_fk_parses_its_arguments():
    from dfp.cli import build_parser

    args = build_parser().parse_args(
        [
            "diagnose-fk",
            "--result",
            "out/ds",
            "--camera",
            "cam.yaml",
            "--output",
            "videos",
            "--episodes",
            "3,7",
            "--top-k",
            "2",
        ]
    )

    assert args.command == "diagnose-fk"
    assert args.result == Path("out/ds")
    assert args.camera == "cam.yaml"
    assert args.output == Path("videos")
    assert args.episodes == "3,7"
    assert args.top_k == 2
    assert args.stage == "fk_consistency"
    assert args.root_uri is None
    assert args.model_path is None


def test_diagnose_fk_forwards_the_locator_overrides(monkeypatch):
    """A result produced elsewhere is diagnosed by repointing both locators."""
    from dfp.diagnostics import fk_video

    captured = {}

    def fake_run(result_dir, **kwargs):
        captured.update(kwargs)
        return Path("videos")

    monkeypatch.setattr(fk_video, "run_fk_diagnostic", fake_run)
    assert (
        main(
            [
                "diagnose-fk",
                "--result",
                "out/ds",
                "--camera",
                "cam.yaml",
                "--output",
                "videos",
                "--root-uri",
                "/local/copy/ds",
                "--model-path",
                "/local/checkout/yam.xml",
            ]
        )
        == 0
    )
    assert captured["root_uri"] == "/local/copy/ds"
    assert captured["model_path"] == "/local/checkout/yam.xml"


def test_parse_episode_list_returns_none_when_not_given():
    assert parse_episode_list(None) is None
    assert parse_episode_list("") is None


def test_parse_episode_list_parses_a_comma_separated_list():
    assert parse_episode_list("3,7") == [3, 7]
    assert parse_episode_list(" 3 , 7 ") == [3, 7]


def test_parse_episode_list_rejects_a_comma_only_value():
    """A value like "," must not silently behave like --episodes was omitted.

    run_fk_diagnostic takes the explicit-selection branch whenever the parsed
    value is not None, so an empty list here would select zero episodes,
    write an empty manifest, and exit 0 instead of failing loudly.
    """
    with pytest.raises(ValueError, match=r"--episodes ','"):
        parse_episode_list(",")


def test_parse_episode_list_rejects_a_whitespace_only_value():
    with pytest.raises(ValueError, match=r"--episodes"):
        parse_episode_list("   ")


def test_parse_episode_list_names_the_offending_token():
    """A non-integer token must be named, not surfaced as a bare int() ValueError."""
    with pytest.raises(
        ValueError, match=r"--episodes '3,abc' has a non-integer value 'abc'"
    ):
        parse_episode_list("3,abc")


def test_diagnose_fk_rejects_a_comma_only_episodes_value(tmp_path, capsys):
    assert (
        main(
            [
                "diagnose-fk",
                "--result",
                str(tmp_path / "result"),
                "--camera",
                "cam.yaml",
                "--output",
                str(tmp_path / "videos"),
                "--episodes",
                ",",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "--episodes" in err
