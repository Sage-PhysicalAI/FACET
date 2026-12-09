"""Parallel file delivery preserves ordering, recovery, and ownership checks."""

from pathlib import Path
from threading import Barrier, Lock
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from dap.config import resolve_run
from dap.outputs.publication import Publisher
from dap.outputs.assembly import assemble_catalog
from dap.storage.objects import ObjectStore


def files(state: ObjectStore, root: Path) -> dict[str, dict[str, Any]]:
    """Create two payloads and one shared metadata artifact."""
    result = {}
    for name, kind in [("a.mp4", "video"), ("b.mp4", "video"), ("meta/info.json", "metadata")]:
        path = root / name.replace("/", "-")
        path.write_bytes(name.encode())
        result[f"optical_flow/ds/{name}"] = {**state.upload_unique("_objects/" + path.name, path),
                                             "metadata": {"kind": kind}}
    return result


def test_parallel_delivery_overlaps_payloads_before_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two payloads overlap, use separate temporary files, then publish metadata."""
    state, output = ObjectStore(str(tmp_path / "state")), ObjectStore(str(tmp_path / "out"))
    artifacts = files(state, tmp_path)
    publisher = Publisher(state, "optical_flow", "ds", "sig", destination=output, delivery_workers=2)
    barrier, lock = Barrier(2), Lock()
    completed = []
    temporary_paths = []
    publish = output.publish_file

    def upload(key: str, path: Path, *, expected: str | None = None, sha256: str | None = None) -> Any:
        """Require real overlapping payload work and metadata ordering."""
        if key.endswith(".mp4"):
            with lock:
                temporary_paths.append(path)
            barrier.wait(timeout=5)
        else:
            assert len(completed) == 2
        reference = publish(key, path, expected=expected, sha256=sha256)
        with lock:
            completed.append(key)
        return reference

    monkeypatch.setattr(output, "publish_file", upload)
    publisher.publish(["unit"], lambda _: artifacts)
    assert len(set(temporary_paths)) == 2
    assert completed[-1].endswith("meta/info.json")
    assert state.read_json(f"{publisher.prefix}/DELIVERED")


def test_failed_parallel_delivery_recovers_without_reupload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failure blocks metadata/completion; retry reuses successful file journals."""
    state, output = ObjectStore(str(tmp_path / "state")), ObjectStore(str(tmp_path / "out"))
    artifacts = files(state, tmp_path)
    publisher = Publisher(state, "optical_flow", "ds", "sig", destination=output, delivery_workers=2)
    publish = output.publish_file
    barrier = Barrier(2)

    def interrupted(key: str, path: Path, *, expected: str | None = None, sha256: str | None = None) -> Any:
        """Fail one concurrent upload after both have started."""
        barrier.wait(timeout=5)
        if key.endswith("b.mp4"):
            raise OSError("upload interrupted")
        return publish(key, path, expected=expected, sha256=sha256)

    monkeypatch.setattr(output, "publish_file", interrupted)
    with pytest.raises(OSError, match="upload interrupted"):
        publisher.publish(["unit"], lambda _: artifacts)
    assert list(output.list()) == ["optical_flow/ds/a.mp4"]
    assert not list(state.list(f"{publisher.prefix}/completed"))
    assert not list(state.list(f"{publisher.prefix}/DELIVERED"))
    uploaded = []

    def recovered(key: str, path: Path, *, expected: str | None = None, sha256: str | None = None) -> Any:
        """Record only the still-missing files."""
        uploaded.append(key)
        return publish(key, path, expected=expected, sha256=sha256)

    monkeypatch.setattr(output, "publish_file", recovered)
    publisher.publish(["unit"], lambda _: pytest.fail("Snapshot must survive failure"))
    assert "optical_flow/ds/a.mp4" not in uploaded
    output._path("optical_flow/ds/b.mp4").write_bytes(b"foreign modification")
    # Repeated publication trusts acknowledgements instead of auditing the same
    # immutable output again. A fresh run audits native identities separately.
    publisher.publish(["unit"], lambda _: {})
    assert output.read("optical_flow/ds/b.mp4") == b"foreign modification"


@pytest.mark.parametrize("workers", [0, True, 17, 1.5])
def test_delivery_worker_config_rejects_invalid_values(run_yaml: Path, workers: object) -> None:
    """Reject invalid concurrency before scheduling or storage access."""
    run = yaml.safe_load(run_yaml.read_text())
    run["output"]["delivery_workers"] = workers
    run_yaml.write_text(yaml.safe_dump(run))
    with pytest.raises(ValueError):
        resolve_run(run_yaml)


def test_delivery_worker_config_is_opt_in(run_yaml: Path) -> None:
    """Old configs remain serial and explicit flow runs can request four workers."""
    assert "delivery_workers" not in resolve_run(run_yaml)["output"]
    run = yaml.safe_load(run_yaml.read_text())
    run["output"]["delivery_workers"] = 4
    run_yaml.write_text(yaml.safe_dump(run))
    assert resolve_run(run_yaml)["output"]["delivery_workers"] == 4


@pytest.mark.parametrize("node,workers", [("optical_flow", 4), ("edge", 4), ("normal", 4)])
def test_delivery_workers_only_apply_to_flow(run_config: dict[str, Any], node: str, workers: int) -> None:
    """Mixed-node runs cannot enable parallel publication for other pipelines."""
    run_config["output"]["delivery_workers"] = 4
    catalog = {"node": node, "dataset_key": "fixture", "dataset_uri": run_config["source"]["root_uri"],
               "signature": "fixture", "publication_groups": []}
    with patch("dap.outputs.assembly.Publisher", wraps=Publisher) as publisher:
        assert assemble_catalog(run_config, catalog)["status"] == "computed_only"
    assert publisher.call_args.kwargs["delivery_workers"] == workers
