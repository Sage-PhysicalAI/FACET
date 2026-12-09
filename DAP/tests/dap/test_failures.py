"""Failure boundaries, worker ownership and durable-state regression cases."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from dap.config import resolve_run
from dap.execution.plan import build_plan, output_store
from dap.lerobot.reader import read_dataset
from dap.outputs.parquet import merge_parts, verify_table
from dap.outputs.publication import Publisher, accepted
from dap.storage.objects import ConflictError, ObjectStore
from tests.dap.fake_models import FixtureWorker


def test_code_identity_tracks_algorithms_without_test_or_vendor_noise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test-only and deployment-managed vendor edits must not invalidate annotations."""
    from dap import provenance

    for relative in ("dap/provenance.py", "dap/annotations/depth/inference.py", "dap/annotations/tests/test_depth.py",
                     "dap/annotations/depth/thirdparty/model.py"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# initial\n")
    monkeypatch.setattr(provenance, "__file__", str(tmp_path / "dap/provenance.py"))
    original = provenance.code_revision()
    (tmp_path / "dap/annotations/tests/test_depth.py").write_text("# new test\n")
    (tmp_path / "dap/annotations/depth/thirdparty/model.py").write_text("# deployment identity owns vendor version\n")
    assert provenance.code_revision() == original
    (tmp_path / "dap/annotations/depth/inference.py").write_text("# changed algorithm\n")
    assert provenance.code_revision() != original


@pytest.mark.parametrize("expected", ["GPU-ray-assigned", "2"])
def test_nested_resident_inherits_gpu(monkeypatch: pytest.MonkeyPatch, expected: str) -> None:
    """Every nested model environment inherits the Ray allocation unchanged."""
    from dap.annotations.instance_segmentation import resident

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", expected)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/parent/venv/lib")
    monkeypatch.setenv("PYTHONPATH", "/parent/packages")
    process = Mock(pid=12345)
    process.poll.return_value = 0
    popen = Mock(return_value=process)
    monkeypatch.setattr(resident.subprocess, "Popen", popen)
    client = resident.ResidentClient(sys.executable, "sam")
    try:
        assert popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == expected
        assert popen.call_args.kwargs["env"]["LOCAL_RANK"] == "0"
        assert "LD_LIBRARY_PATH" not in popen.call_args.kwargs["env"]
        assert "/parent/packages" not in popen.call_args.kwargs["env"]["PYTHONPATH"]
    finally:
        client.close()
        client.log_path.unlink()


@pytest.mark.parametrize("key", ["ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"])
def test_credentials_cannot_enter_persisted_yaml(run_yaml: Path, key: str) -> None:
    """Secret values belong in worker environments instead of serialized plans."""
    path = run_yaml.parent / "env.yaml"
    value = yaml.safe_load(path.read_text())
    value["runtimes"]["cpu_fixture"]["env"] = {key: "test-placeholder"}
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="credentials"):
        resolve_run(run_yaml)


def test_tokenizer_environment_is_not_mistaken_for_secret(run_yaml: Path) -> None:
    """Operational TOKENIZERS variables remain available to model environments."""
    path = run_yaml.parent / "env.yaml"
    value = yaml.safe_load(path.read_text())
    value["runtimes"]["cpu_fixture"]["env"] = {"TOKENIZERS_PARALLELISM": "false"}
    path.write_text(yaml.safe_dump(value))
    assert resolve_run(run_yaml)["environment"]["runtimes"]["cpu_fixture"]["env"]["TOKENIZERS_PARALLELISM"] == "false"


@pytest.mark.parametrize("field,value", [("episode_index", True), ("length", 3.5), ("dataset_from_index", -1)])
def test_invalid_episode_metadata_is_not_coerced(lerobot_root: Path, field: str, value: Any) -> None:
    """Malformed public metadata fails before a model/GPU is allocated."""
    path = lerobot_root / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.ParquetFile(path).read()
    replacement = [value, value] if isinstance(value, bool) else [value, table[field][1].as_py()]
    table = table.set_column(table.schema.get_field_index(field), field, pa.array(replacement))
    pq.write_table(table, path)
    with pytest.raises(ValueError):
        read_dataset(ObjectStore(str(lerobot_root)), json.loads((lerobot_root / "meta/info.json").read_text()))


def test_invalid_calibration_nan_persistence_is_detected(lerobot_root: Path, tmp_path: Path) -> None:
    """Valid NaN missing vectors round-trip, while changed real pose values fail."""
    source = pq.ParquetFile(lerobot_root / "data/chunk-000/file-003.parquet").read()
    feature = "observation.camera_pose.top"
    part = source.slice(0, 3).append_column(feature, pa.array([list(range(16))] * 3, type=pa.list_(pa.float32(), 16)))
    table = merge_parts(source, None, [part], dense=True)
    path = tmp_path / "pose.parquet"
    pq.write_table(table, path)
    verify_table(path, table)
    damaged = table.set_column(5, feature, pa.array([[0.] * 16] * 6, type=part[feature].type))
    pq.write_table(damaged, path)
    with pytest.raises(ValueError, match="values changed"):
        verify_table(path, table)


def test_unpublished_configuration_change_requires_new_inference(run_config: dict[str, Any]) -> None:
    """An unpublished old snapshot cannot be mistaken for compatible inference cache."""
    from dap.execution.runner import run_plan

    plan = build_plan(run_config)
    catalog = plan["catalogs"][0]
    Publisher(output_store(run_config), catalog["node"], catalog["dataset_key"], "different").publish(["old"], lambda parent: {})
    with pytest.raises(ValueError, match="Inference cache is incomplete"):
        run_plan(plan, publication_only=True)


def test_tampered_accepted_artifact_is_not_reused(run_config: dict[str, Any]) -> None:
    """A receipt alone cannot claim success when its object is altered."""
    plan = build_plan(run_config)
    worker = FixtureWorker(run_config, run_config["nodes"][0])
    try:
        receipt = worker.execute(plan["tasks"][0])
    finally:
        worker.close()
    store = output_store(run_config)
    store.write(receipt["artifacts"][0]["key"], b"damaged")
    with pytest.raises(ConflictError, match="changed"):
        accepted(store, receipt["unit_id"], receipt["signature"])


def test_controller_imports_do_not_load_model_libraries() -> None:
    """An independent interpreter can import planning/execution without Torch/CUDA."""
    code = "import sys; import dap.execution.runner, dap.cli; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_resident_timeout_reaps_process(run_config: dict[str, Any], tmp_path: Path) -> None:
    """A blocked inference cannot keep the model process alive after its deadline."""
    from dap.execution.resident import ResidentClient

    client = ResidentClient(run_config["environment"]["runtimes"]["cpu_fixture"], "tests.dap.fake_models:IdleFixture", {"delay": 60}, 2)
    try:
        with pytest.raises(TimeoutError):
            client.request("annotate", work={}, output=str(tmp_path / "attempt"))
    finally:
        client.terminate()
    assert client.process.poll() is not None


def test_model_lease_serializes_same_gpu_residents(run_config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A replacement waits for the previous model process to release its GPU lease."""
    from dap.execution.resident import ResidentClient

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-fixture")
    runtime = run_config["environment"]["runtimes"]["cpu_fixture"]
    first = ResidentClient(runtime, "tests.dap.fake_models:IdleFixture", {}, 10, lease_directory=tmp_path / "leases")
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ResidentClient, runtime, "tests.dap.fake_models:IdleFixture", {}, 10, lease_directory=tmp_path / "leases")
        try:
            with pytest.raises(FutureTimeout):
                future.result(timeout=.5)
        finally:
            first.close()
        second = future.result(timeout=5)
        second.close()
        assert second.process.poll() is not None
