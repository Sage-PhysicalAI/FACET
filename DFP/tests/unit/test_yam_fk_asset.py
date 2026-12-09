from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

# mujoco is an optional dependency; only MJCF models need it.
pytest.importorskip("mujoco")

from dfp.utils.mjcf_fk import MJCFModel  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ASSET_DIR = REPO / "assets" / "robots" / "yam"
MODEL_PATH = ASSET_DIR / "yam_fk.xml"

GOLDEN = {
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0): [
        [0.0, 0.0, 1.0, 0.245],
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.164],
        [0.0, 0.0, 0.0, 1.0],
    ],
    (0.0, 1.047, 1.047, 0.0, 0.0, 0.0): [
        [0.0, 0.0, 1.0, 0.376954836306373],
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.392604625379985],
        [0.0, 0.0, 0.0, 1.0],
    ],
    (0.3, 0.7, 1.2, -0.4, 0.5, -0.6): [
        [-0.032169176019710, 0.215932874647314, 0.975878136736734, 0.240371742632757],
        [-0.528637852367430, 0.824958200658588, -0.199964967458040, -0.010957013181729],
        [-0.848237681996363, -0.522318830612770, 0.087612065543192, 0.466469404076410],
        [0.0, 0.0, 0.0, 1.0],
    ],
}


def test_yam_asset_has_pinned_provenance_and_no_mesh_dependency():
    root = ET.parse(MODEL_PATH).getroot()
    assert root.tag == "mujoco"
    assert not root.findall(".//mesh")
    assert not root.findall(".//geom")
    assert not root.findall(".//include")
    assert {item.attrib["name"] for item in root.findall(".//joint")} == {
        f"joint{index}" for index in range(1, 7)
    }
    notice = (ASSET_DIR / "NOTICE.md").read_text(encoding="utf-8")
    assert "6bc6586721cf0c409ccee80f675a28de9b9b2f5e" in notice
    assert "a797c4c27d1c074eb24b04d9cf13cef9a66589f135ebf35bb22f2be3b86f7d28" in notice
    assert hashlib.sha256((ASSET_DIR / "LICENSE").read_bytes()).hexdigest() == (
        "dc46c3a7dc48221aa783e634d15db0f816ba83ba5cdb77bbaa91525c61c7552f"
    )


def test_yam_fk_only_model_matches_pinned_upstream_golden_poses():
    model = MJCFModel(MODEL_PATH)
    context = model.create_context()
    names = [f"joint{index}" for index in range(1, 7)]
    model.validate_joint_names(names)
    for values, expected in GOLDEN.items():
        model.forward(context, dict(zip(names, values)))
        world_from_base = model.target_pose(context, "arm", "body")
        world_from_ee = model.target_pose(context, "grasp_site", "site")
        base_from_ee = np.linalg.inv(world_from_base) @ world_from_ee
        assert np.allclose(base_from_ee, expected, rtol=0.0, atol=1e-12)
