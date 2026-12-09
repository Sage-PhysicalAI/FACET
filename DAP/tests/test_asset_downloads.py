"""Verify asset integrity, safe replacement, manual assets and path boundaries."""

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from scripts import download_assets as assets


@pytest.fixture
def asset(tmp_path: Path) -> dict:
    """Provide a tiny remote asset with a known digest."""
    return {
        "name": "model",
        "target": "weights/model.bin",
        "path": tmp_path / "weights/model.bin",
        "url": "https://example.org/model.bin",
        "sha256": hashlib.sha256(b"complete").hexdigest(),
        "pipelines": ["depth"],
        "manual": False,
    }


def test_download_and_verified_skip(
    asset: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publish verified bytes and avoid re-downloading complete files."""
    fetch = Mock(side_effect=lambda item, path: path.write_bytes(b"complete"))
    monkeypatch.setattr(assets, "fetch", fetch)
    assert assets.ensure_asset(asset, False)
    assert assets.ensure_asset(asset, False)
    assert asset["path"].read_bytes() == b"complete"
    assert fetch.call_count == 1


def test_invalid_download_preserves_original(
    asset: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed integrity check cannot replace the user's existing target."""
    target = asset["path"]
    target.parent.mkdir()
    target.write_bytes(b"original")
    monkeypatch.setattr(
        assets, "fetch", lambda item, path: path.write_bytes(b"corrupt")
    )
    with pytest.raises(ValueError, match="checksum"):
        assets.ensure_asset(asset, False)
    assert target.read_bytes() == b"original"
    assert not target.with_name(target.name + ".part").exists()


def test_verified_partial_is_published(
    asset: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed partial left by interruption can be committed without network."""
    target = asset["path"]
    target.parent.mkdir()
    target.with_name(target.name + ".part").write_bytes(b"complete")
    fetch = Mock()
    monkeypatch.setattr(assets, "fetch", fetch)
    assert assets.ensure_asset(asset, False)
    fetch.assert_not_called()


@pytest.mark.parametrize("manual,check", [(True, False), (False, True)])
def test_no_network_or_writes_for_manual_and_check(
    asset: dict, monkeypatch: pytest.MonkeyPatch, manual: bool, check: bool
) -> None:
    """Read-only and manual resources do not create paths or contact servers."""
    asset["manual"] = manual
    fetch = Mock()
    monkeypatch.setattr(assets, "fetch", fetch)
    assert not assets.ensure_asset(asset, check)
    assert not asset["path"].parent.exists()
    fetch.assert_not_called()


@pytest.mark.parametrize("target", ["../escape", "/absolute", "weights/../../escape"])
def test_reject_traversal(asset: dict, tmp_path: Path, target: str) -> None:
    """An untrusted manifest cannot write outside the declared root."""
    item = {k: v for k, v in asset.items() if k != "path"}
    item["target"] = target
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"assets": [item]}))
    with pytest.raises(ValueError, match="escapes"):
        assets.load_assets(manifest, tmp_path, [])


def test_manifest_selection_and_invalid_hash(asset: dict, tmp_path: Path) -> None:
    """Selection rejects typos and every download requires an exact SHA256."""
    item = {k: v for k, v in asset.items() if k != "path"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"assets": [item]}))
    assert len(assets.load_assets(manifest, tmp_path, ["depth"])) == 1
    with pytest.raises(ValueError, match="Unknown"):
        assets.load_assets(manifest, tmp_path, ["typo"])
    item["sha256"] = ""
    manifest.write_text(json.dumps({"assets": [item]}))
    with pytest.raises(ValueError, match="SHA256"):
        assets.load_assets(manifest, tmp_path, [])


@pytest.mark.parametrize("owners", [None, [], "depth", [""]])
def test_asset_requires_explicit_pipeline_ownership(asset: dict[str, Any], tmp_path: Path, owners: Any) -> None:
    """Missing ownership must not silently select the retired HaWoR pipeline."""
    item = {key: value for key, value in asset.items() if key not in {"path", "pipelines"}}
    if owners is not None:
        item["pipelines"] = owners
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"assets": [item]}))
    with pytest.raises(ValueError, match="explicit pipeline ownership"):
        assets.load_assets(manifest, tmp_path, [])
    assert not (tmp_path / "weights").exists()


def test_shipped_manifest_selects_active_pipelines_without_writes(tmp_path: Path) -> None:
    """The retained real asset list validates and rejects a removed capability."""
    from dap.registry import NODES

    manifest = Path(__file__).resolve().parents[1] / "assets/assets.yaml"
    entries = assets.load_assets(manifest, tmp_path, [])
    assert len(entries) == 39
    assert {name for item in entries for name in item["pipelines"]} <= set(NODES)
    with pytest.raises(ValueError, match="Unknown pipelines"):
        assets.load_assets(manifest, tmp_path, ["hawor"])
    assert not list(tmp_path.iterdir())


def test_duplicate_target(asset: dict, tmp_path: Path) -> None:
    """Two entries must not overwrite the same target."""
    item = {k: v for k, v in asset.items() if k != "path"}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"assets": [item, dict(item, name="other")]}))
    with pytest.raises(ValueError, match="Duplicate"):
        assets.load_assets(manifest, tmp_path, [])


def test_token_not_in_argv_or_forwarded_to_other_host(
    asset: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF authentication stays out of process arguments and unrelated hosts."""
    token = "hf_test_secret_value"
    monkeypatch.setenv("HF_TOKEN", token)
    run = Mock()
    monkeypatch.setattr(assets.subprocess, "run", run)
    asset["url"] = "https://huggingface.co/repo/resolve/main/model"
    assets.fetch(asset, tmp_path / "partial")
    command = run.call_args.args[0]
    assert token not in " ".join(command)
    assert "--header" in command
    assert not Path(command[-1][1:]).exists()
    asset["url"] = "https://example.org/model"
    assets.fetch(asset, tmp_path / "partial")
    assert "--header" not in run.call_args.args[0]
