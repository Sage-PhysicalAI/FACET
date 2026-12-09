"""The shipped configuration templates are complete, valid and free of deployment details."""
import re
from pathlib import Path

import yaml

from dap.config import resolve_run
from dap.registry import NODES, definition

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = sorted((ROOT / "configs").glob("nodes/*.yaml"))


def test_every_node_type_has_one_template() -> None:
    """Users find a starting point for each registered node and nothing dataset-specific."""
    assert {path.stem for path in TEMPLATES} == set(NODES)
    assert sorted(path.name for path in (ROOT / "configs").iterdir() if path.is_file()) == [
        "README.md", "README.zh.md", "dataset.example.yaml", "environment.example.yaml", "run.example.yaml"]


def test_templates_explain_their_parameters() -> None:
    """Every parameter a template sets carries a default or a comment in the same file."""
    for path in TEMPLATES:
        text = path.read_text()
        documented = {line.split(":")[0].strip() for line in text.splitlines() if line.strip()}
        for key in yaml.safe_load(text)["params"]:
            assert definition(path.stem).defaults.get(key) is not None or key in documented, (path.name, key)


def test_example_run_resolves_every_template() -> None:
    """The example run is a complete configuration for its node and a valid base for the others."""
    config = resolve_run(ROOT / "configs/run.example.yaml")
    assert [node["type"] for node in config["nodes"]] == ["depth"]
    for path in TEMPLATES:
        node = yaml.safe_load(path.read_text())
        spec = definition(node["type"])
        spec.validate(node["params"])
        low, high = spec.gpus_per_worker
        assert low <= node["resources"]["num_gpus"] and (high is None or node["resources"]["num_gpus"] <= high)
        assert node["runtime"] in config["environment"]["runtimes"], path.name


def test_templates_carry_no_deployment_details() -> None:
    """Examples point at placeholder paths instead of a particular cluster, bucket or person."""
    for path in (ROOT / "configs").rglob("*"):
        if path.suffix in {".yaml", ".md"}:
            text = path.read_text()
            # No particular cluster, bucket or person: every bucket is a placeholder and no
            # absolute path points at a machine location.
            for bucket in re.findall(r"s3://([\w.-]+)", text):
                assert bucket in {"your-bucket", "bucket"}, (path.relative_to(ROOT), bucket)
            machine_roots = r"(?:data|mnt|ceph|opt|shared|home|root|srv)"
            for machine_path in re.findall(rf"(?<![\w./-])/{machine_roots}(?:/[\w.-]+)+", text):
                assert not machine_path, (path.relative_to(ROOT), machine_path)
