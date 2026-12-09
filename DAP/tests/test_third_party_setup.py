"""Check pinned source revisions and idempotent local compatibility patches."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts.setup_third_party import prepare_repository


def test_patch_lifecycle(tmp_path: Path) -> None:
    """Apply a reviewed patch once, then reject commit and patch drift."""
    repo = tmp_path / "third_party/sample"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.invalid"],
        check=True,
    )
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    source = repo / "source.txt"
    source.write_text("original\n")
    subprocess.run(["git", "-C", str(repo), "add", "source.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "fixture"], check=True)
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    source.write_text("patched\n")
    patch = tmp_path / "sample.patch"
    patch.write_bytes(subprocess.check_output(["git", "-C", str(repo), "diff"]))
    source.write_text("original\n")
    entry = {
        "name": "sample",
        "path": "third_party/sample",
        "commit": head,
        "patch": "sample.patch",
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
    }
    with pytest.raises(ValueError, match="not applied"):
        prepare_repository(tmp_path, entry, True)
    prepare_repository(tmp_path, entry, False)
    prepare_repository(tmp_path, entry, False)
    prepare_repository(tmp_path, entry, True)
    assert source.read_text() == "patched\n"
    from dap.runtime.source_dependencies import check_node_sources

    # Production launch verification consumes the same pinned patch contract.
    manifest = tmp_path / 'third_party/manifest.json'
    manifest.write_text(json.dumps({'repositories': [{**entry, 'name': 'sam3'}]}))
    runtime = {'working_dir': str(tmp_path), 'env': {'ANNO_RESOURCE_ROOT': str(tmp_path)}}
    check_node_sources({'type': 'instance_segmentation'}, runtime)
    source.write_text('original\n')
    with pytest.raises(ValueError, match='Patch not applied.*setup_third_party'):
        check_node_sources({'type': 'instance_segmentation'}, runtime)
    source.write_text('patched\n')
    with pytest.raises(ValueError, match="Unexpected commit"):
        prepare_repository(tmp_path, dict(entry, commit="0" * 40), True)
    patch.write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        prepare_repository(tmp_path, entry, True)


def test_unused_source_stacks_are_not_required(tmp_path: Path) -> None:
    """Feature nodes and source-geometry export do not need SAM or DA3."""
    from dap.runtime.source_dependencies import check_node_sources

    runtime = {'working_dir': str(tmp_path)}
    check_node_sources({'type': 'dinov2'}, runtime)
    check_node_sources({'type': 'clip'}, runtime)
    check_node_sources({'type': 'robot_camera_calibration', 'params': {'method': 'source_export'}}, runtime)


def test_runtime_rejects_missing_source_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A copied model environment cannot silently lose its dependency contract."""
    from dap.runtime.source_dependencies import check_node_sources

    monkeypatch.delenv('ANNO_RESOURCE_ROOT', raising=False)
    with pytest.raises(ValueError, match='ANNO_RESOURCE_ROOT'):
        check_node_sources({'type': 'instance_segmentation'}, {'working_dir': str(tmp_path)})


def test_sam_worker_uses_configured_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native SAM workers must import the selected source, not an old site install."""
    from unittest.mock import Mock

    from dap.annotations.instance_segmentation import resident

    process = Mock(pid=123, poll=Mock(return_value=0))
    start = Mock(return_value=process)
    monkeypatch.setattr(resident.subprocess, "Popen", start)
    monkeypatch.setenv("ANNO_RESOURCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    client = resident.ResidentClient("/unused/python", "sam")
    try:
        environment = start.call_args.kwargs["env"]
        assert environment["PYTHONPATH"].split(":")[0] == str(
            tmp_path / "third_party/sam3"
        )
        assert environment["CUDA_VISIBLE_DEVICES"] == "3"
    finally:
        client.close()
        client.log_path.unlink()
