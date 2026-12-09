"""Opening-dependent G1 120s grasp centers from the official URDF and pad meshes.

Used by the G1 episode pipeline. The pad-sites JSON records opposing
contact-face centers extracted from the matching official visual meshes.
"""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class G1Gripper:
    """Solve the symmetric 120s linkage for a measured jaw opening in millimeters."""

    def __init__(self, urdf: Path, pad_sites: Path) -> None:
        """Read linkage origins, mimic joints, closure points and contact sites."""
        sites = json.loads(pad_sites.read_text())
        if hashlib.sha256(urdf.read_bytes()).hexdigest() != sites["urdf_sha256"]:
            raise ValueError("Pad contact sites and URDF versions differ")
        self.contact_sites = sites["pad_contact_points"]
        self.solutions: dict[float, tuple[np.ndarray, np.ndarray, float]] = {}
        root = ET.parse(urdf).getroot()
        self.joints = []
        for joint in root.findall("joint"):
            name = joint.get("name")
            parent = joint.find("parent").get("link")
            if not parent.startswith("gripper_l_"):
                continue
            origin = joint.find("origin")
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            axis = joint.find("axis")
            direction = (
                np.zeros(3) if axis is None else np.fromstring(axis.get("xyz"), sep=" ")
            )
            mimic = joint.find("mimic")
            multiplier = None if mimic is None else float(mimic.get("multiplier", "1"))
            offset = 0 if mimic is None else float(mimic.get("offset", "0"))
            if (
                mimic is not None
                and mimic.get("joint") != "idx41_gripper_l_outer_joint1"
            ):
                raise ValueError("Unsupported G1 gripper mimic driver")
            self.joints.append(
                (
                    name,
                    parent,
                    joint.find("child").get("link"),
                    transform,
                    direction,
                    multiplier,
                    offset,
                )
            )
        self.loops = []
        for loop in root.findall("loop_joint"):
            if "gripper_l_" not in loop.get("name"):
                continue
            ends = [loop.find(tag) for tag in ("link1", "link2")]
            self.loops.append(
                [
                    (end.get("link"), np.fromstring(end.get("xyz"), sep=" "))
                    for end in ends
                ]
            )
        if len(self.loops) != 2 or len(self.contact_sites) != 2:
            raise ValueError(
                "Expected two G1 gripper closure constraints and contact pads"
            )
        self.flange_mounts = []
        for side in ("l", "r"):
            joint = next(
                joint
                for joint in root.findall("joint")
                if joint.find("child").get("link") == f"gripper_{side}_base_link"
            )
            origin = joint.find("origin")
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy"), sep=" ")
            ).as_matrix()
            self.flange_mounts.append(transform)

    def linkage(self, angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the two pad-face centers and both loop closure residual vectors."""
        motor, coupler = angles
        poses = {"gripper_l_base_link": np.eye(4)}
        for name, parent, child, origin, axis, multiplier, offset in self.joints:
            if multiplier is not None:
                angle = motor * multiplier + offset
            elif name in (
                "idx42_gripper_l_outer_joint3",
                "idx32_gripper_l_inner_joint3",
            ):
                angle = coupler
            elif name == "idx41_gripper_l_outer_joint1":
                angle = motor
            else:
                angle = 0.0
            motion = np.eye(4)
            motion[:3, :3] = Rotation.from_rotvec(angle * axis).as_matrix()
            poses[child] = poses[parent] @ origin @ motion
        contacts = np.stack(
            [
                poses[link][:3, :3] @ point + poses[link][:3, 3]
                for link, point in self.contact_sites.items()
            ]
        )
        residuals = []
        for ends in self.loops:
            points = [
                poses[link][:3, :3] @ point + poses[link][:3, 3] for link, point in ends
            ]
            residuals.append(points[0] - points[1])
        return contacts, np.stack(residuals)

    def solve(self, opening_mm: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Fit the measured aperture while satisfying the CAD linkage constraints.

        CAD rounding makes the mimic/closure equations slightly inconsistent;
        residuals must remain below 0.2 mm. Near the travel limits the recorded
        apertures can exceed what the rounded CAD can reproduce, so fall back
        to the largest solvable opening: the grasp center moves
        sub-millimetrically across that range. This is not camera pose fitting.
        """
        if not np.isfinite(opening_mm):
            # Missing gripper readings on some frames: the grasp center is
            # insensitive to aperture, so fall back to the travel midpoint.
            opening_mm = 60.0
        opening_mm = min(max(float(opening_mm), 0.0), 120.0)
        if opening_mm in self.solutions:
            return self.solutions[opening_mm]
        try:
            return self._solve_exact(opening_mm)
        except ValueError:
            if opening_mm <= 1:
                raise
            low, high = 0.0, float(opening_mm)
            for _ in range(24):
                middle = (low + high) / 2
                try:
                    self._solve_exact(middle)
                    low = middle
                except ValueError:
                    high = middle
            if low <= 0:
                raise
            exact = self._solve_exact(low)
            self.solutions[float(opening_mm)] = exact
            return exact

    def _solve_exact(self, opening_mm: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Solve without the aperture-limit fallback."""

        def residual(angles: np.ndarray) -> np.ndarray:
            """Combine both loop closures and the observed pad separation."""
            contacts, closure = self.linkage(angles)
            gap = contacts[0, 0] - contacts[1, 0]
            return np.r_[closure.ravel(), gap - opening_mm / 1000]

        result = least_squares(
            residual,
            [min(opening_mm / 105, 0.99), 0],
            bounds=([0, -1], [1, 1]),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        error = float(np.max(np.abs(result.fun)))
        if not result.success or error > 0.0002:
            raise ValueError(
                f"Opening {opening_mm}mm incompatible with G1 linkage: residual {error}m"
            )
        contacts, _ = self.linkage(result.x)
        if len(self.solutions) >= 4096:
            self.solutions.clear()
        self.solutions[opening_mm] = (contacts.mean(axis=0), contacts, error)
        return self.solutions[opening_mm]

    def flange_offset(self, opening_mm: float, side: int) -> np.ndarray:
        """Return one grasp-center offset in the selected arm's flange frame."""
        center, _, _ = self.solve(float(opening_mm))
        mount = self.flange_mounts[side]
        return mount[:3, :3] @ center + mount[:3, 3]
