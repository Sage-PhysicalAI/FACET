"""G1 kinematics for head-mounted camera calibration.

The official URDF supplies the 7-DoF arm, waist, and head chains. Mesh archives
contain link-local visual geometry extracted from the matching official USD.
Moving fingers are excluded until their closed-loop opening model is calibrated.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .gripper import G1Gripper


class G1Model:
    """Replay G1 states and expose both arms in the moving head-link frame."""

    def __init__(
        self,
        urdf: Path,
        mesh_archive: Path | None = None,
        pad_sites: Path | None = None,
    ) -> None:
        """Read the official kinematic tree and optional link-local visual meshes."""
        root = ET.parse(urdf).getroot()
        self.gripper = G1Gripper(urdf, pad_sites) if pad_sites is not None else None
        self.joints = []
        pending = list(root.findall("joint"))
        known = {"base_link"}
        while pending:
            ready = [
                joint for joint in pending if joint.find("parent").get("link") in known
            ]
            if not ready:
                raise ValueError("Disconnected or cyclic G1 kinematic tree")
            for joint in ready:
                kind = joint.get("type")
                if kind not in ("fixed", "revolute", "prismatic"):
                    raise ValueError(f"Unsupported joint type {kind}")
                origin = joint.find("origin")
                transform = np.eye(4)
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
                axis = joint.find("axis")
                direction = (
                    np.zeros(3)
                    if axis is None
                    else np.fromstring(axis.get("xyz"), sep=" ")
                )
                child = joint.find("child").get("link")
                self.joints.append(
                    (
                        joint.get("name"),
                        kind,
                        joint.find("parent").get("link"),
                        child,
                        transform,
                        direction,
                    )
                )
                known.add(child)
                pending.remove(joint)
        required = {"head_link2", "arm_l_end_link", "arm_r_end_link"}
        if not required.issubset(known):
            raise ValueError("URDF is missing required G1 head/flange links")
        self.poses: dict[str, np.ndarray] = {}
        self.base_delta = np.zeros(3)
        self.local_vertices = []
        self.links = []
        if mesh_archive is not None:
            with np.load(mesh_archive, allow_pickle=False) as archive:
                self.links = archive["links"].tolist()
                faces, arms, offset = [], [], 0
                for link in self.links:
                    vertices = archive[f"{link}_vertices"]
                    self.local_vertices.append(vertices)
                    faces.append(archive[f"{link}_faces"] + offset)
                    arms.extend([0 if "_l_" in link else 1] * len(vertices))
                    offset += len(vertices)
                self.faces = np.concatenate(faces).astype(np.int32)
                self.vertex_arm = np.asarray(arms)

    def set_state(self, states: dict[str, np.ndarray], index: int) -> None:
        """Map measured joints to the official G1 chain, without dynamics."""
        if self.gripper is not None:
            self.openings_mm = states["effector"][index]
        values = {
            "idx01_body_joint1": states["waist"][index, 1],
            "idx02_body_joint2": states["waist"][index, 0],
            "idx11_head_joint1": states["head"][index, 0],
            "idx12_head_joint2": states["head"][index, 1],
        }
        for side, code, offset in (("left", "l", 20), ("right", "r", 60)):
            values.update(
                {
                    f"idx{offset + number}_arm_{code}_joint{number}": angle
                    for number, angle in enumerate(states[f"{side}_joint"][index], 1)
                }
            )
        self.poses = {"base_link": np.eye(4)}
        for name, kind, parent, child, origin, axis in self.joints:
            motion = np.eye(4)
            angle = values.get(name, 0.0)
            if kind == "revolute":
                motion[:3, :3] = Rotation.from_rotvec(angle * axis).as_matrix()
            elif kind == "prismatic":
                motion[:3, 3] = angle * axis
            self.poses[child] = self.poses[parent] @ origin @ motion
        for pose in self.poses.values():
            pose[:3, 3] += self.base_delta

    def calibrate_base(self, states: dict[str, np.ndarray]) -> np.ndarray:
        """Measure the URDF-root-to-source-frame translation from end states.

        The recorded ``states.end`` flange positions are expressed in the
        dataset's source frame, while ``self.poses`` live in URDF-root
        coordinates.  Their difference is a single constant translation
        (verified below 5 mm by ``prepare``); applying it once here keeps
        mesh rendering, FK and grasp centers in the frame the camera
        calibration expects.
        """
        if len(states["end"]) == 0:
            raise ValueError("Base calibration requires source flange frames")
        self.base_delta = np.zeros(3)
        deltas = []
        for index in range(0, len(states["end"]), max(1, len(states["end"]) // 50)):
            self.set_state(states, index)
            flanges = np.stack(
                [self.poses[f"arm_{side}_end_link"][:3, 3] for side in ("l", "r")]
            )
            deltas.append(states["end"][index].reshape(2, 3) - flanges)
        self.base_delta = np.median(np.concatenate(deltas), axis=0)
        # Replay the first state so callers see corrected poses immediately.
        self.set_state(states, 0)
        return self.base_delta

    def vertices(self) -> np.ndarray:
        """Return arm and fixed gripper-housing geometry in head_link2 coordinates."""
        head_from_base = np.linalg.inv(self.poses["head_link2"])
        vertices = []
        for link, local in zip(self.links, self.local_vertices):
            pose = head_from_base @ self.poses[link]
            vertices.append(local @ pose[:3, :3].T + pose[:3, 3])
        return np.concatenate(vertices).astype(np.float32)

    def endpoints(self) -> np.ndarray:
        """Return two grasp centers, one between each gripper's opposing pads."""
        if self.gripper is None:
            raise ValueError("Grasp-center export requires verified pad-sites geometry")
        head_from_base = np.linalg.inv(self.poses["head_link2"])
        points = []
        for index, side in enumerate(("l", "r")):
            pose = head_from_base @ self.poses[f"arm_{side}_end_link"]
            offset = self.gripper.flange_offset(float(self.openings_mm[index]), index)
            points.append(pose[:3, :3] @ offset + pose[:3, 3])
        return np.stack(points)

    def finger_workspace(self) -> np.ndarray:
        """Bound unmodeled moving fingers for a fixed initial-pose loss exclusion.

        The G1 120s fingers extend beyond the fixed housing. A conservative box
        is used only for exclusion, never as a rendered replacement mesh.
        """
        corners = np.array(
            [
                [x, y, z]
                for x in (-0.11, 0.11)
                for y in (-0.045, 0.045)
                for z in (0.095, 0.255)
            ]
        )
        head_from_base = np.linalg.inv(self.poses["head_link2"])
        return np.stack(
            [
                corners
                @ (head_from_base @ self.poses[f"gripper_{side}_base_link"])[:3, :3].T
                + (head_from_base @ self.poses[f"gripper_{side}_base_link"])[:3, 3]
                for side in ("l", "r")
            ]
        )
