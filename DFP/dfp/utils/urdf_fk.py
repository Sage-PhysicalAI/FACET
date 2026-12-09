"""Minimal deterministic URDF forward kinematics for scalar-joint robots."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


def _vector(text: str | None, width: int, default: list[float]) -> np.ndarray:
    values = default if text is None else [float(item) for item in text.split()]
    if len(values) != width or not np.isfinite(values).all():
        raise ValueError(f"expected {width} finite values, got {values!r}")
    return np.asarray(values, dtype=np.float64)


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64).reshape(3)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotvec_matrix(rotvec: np.ndarray) -> np.ndarray:
    vector = np.asarray(rotvec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vector))
    if angle < 1.0e-12:
        return np.eye(3, dtype=np.float64) + _skew(vector)
    axis = vector / angle
    skew = _skew(axis)
    return (
        np.eye(3, dtype=np.float64)
        + math.sin(angle) * skew
        + (1.0 - math.cos(angle)) * (skew @ skew)
    )


def rotation_error_degrees(actual: np.ndarray, expected: np.ndarray) -> float:
    relative = np.asarray(actual).T @ np.asarray(expected)
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    out[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return out


SUPPORTED_JOINT_KINDS = frozenset({"fixed", "revolute", "continuous", "prismatic"})


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray

    def require_supported(self) -> None:
        if self.kind not in SUPPORTED_JOINT_KINDS:
            raise ValueError(
                f"joint {self.name!r}: unsupported URDF type {self.kind!r}; "
                "only fixed/revolute/continuous/prismatic are supported"
            )

    def motion(self, value: float) -> np.ndarray:
        self.require_supported()
        if self.kind == "fixed":
            return np.eye(4, dtype=np.float64)
        if self.kind in ("revolute", "continuous"):
            return transform(rotvec_matrix(self.axis * value), np.zeros(3))
        return transform(np.eye(3), self.axis * value)


class URDFModel:
    """Parse kinematic links and evaluate poses without mesh dependencies."""

    model_format = "urdf"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        root = ET.parse(self.path).getroot()
        links = {str(element.attrib["name"]) for element in root.findall("link")}
        if not links:
            raise ValueError(f"{self.path}: URDF contains no links")

        self.joints: dict[str, Joint] = {}
        self.child_joint: dict[str, Joint] = {}
        self._chain_targets: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}
        for element in root.findall("joint"):
            name = str(element.attrib["name"])
            kind = str(element.attrib.get("type", ""))
            parent_element = element.find("parent")
            child_element = element.find("child")
            if parent_element is None or child_element is None:
                raise ValueError(f"joint {name!r}: missing parent or child")
            parent = str(parent_element.attrib["link"])
            child = str(child_element.attrib["link"])
            if parent not in links or child not in links:
                raise ValueError(f"joint {name!r}: references an unknown link")
            origin_element = element.find("origin")
            xyz = _vector(
                None if origin_element is None else origin_element.attrib.get("xyz"),
                3,
                [0.0, 0.0, 0.0],
            )
            rpy = _vector(
                None if origin_element is None else origin_element.attrib.get("rpy"),
                3,
                [0.0, 0.0, 0.0],
            )
            axis_element = element.find("axis")
            axis = _vector(
                None if axis_element is None else axis_element.attrib.get("xyz"),
                3,
                [1.0, 0.0, 0.0],
            )
            if kind != "fixed":
                norm = float(np.linalg.norm(axis))
                if norm < 1.0e-12:
                    raise ValueError(f"joint {name!r}: axis has zero length")
                axis = axis / norm
            joint = Joint(
                name=name,
                kind=kind,
                parent=parent,
                child=child,
                origin=transform(rpy_matrix(rpy), xyz),
                axis=axis,
            )
            if name in self.joints:
                raise ValueError(f"duplicate joint name {name!r}")
            if child in self.child_joint:
                raise ValueError(f"link {child!r} has multiple parent joints")
            self.joints[name] = joint
            self.child_joint[child] = joint
        self.links = links

    def validate_joint_names(self, names: Sequence[str]) -> None:
        unknown = sorted(set(names) - set(self.joints))
        if unknown:
            raise ValueError(f"URDF has no joints {unknown}")
        non_scalar = [
            name
            for name in names
            if self.joints[name].kind not in ("revolute", "continuous", "prismatic")
        ]
        if non_scalar:
            raise ValueError(
                f"mapped joints must be scalar movable joints: {non_scalar}"
            )

    def validate_joints_affect_target(
        self, names: Sequence[str], target: str, target_type: str
    ) -> None:
        """Reject mapped joints that are absent from the chain to ``target``.

        ``pose`` only walks the parent chain, so a joint outside it contributes
        nothing.  Without this check a wrong-arm or wrong-link mapping yields a
        constant pose that reads as a genuine FK mismatch.
        """
        self.validate_target(target, target_type)
        chain = {joint.name for joint in self._chain(target)}
        unused = sorted(set(names) - chain)
        if unused:
            raise ValueError(
                f"{self.path}: mapped joints are not on the chain to "
                f"{target!r}: {unused}"
            )

    def create_context(self) -> dict[str, float]:
        return {}

    def validate_target(self, name: str, target_type: str) -> None:
        if target_type not in ("auto", "link"):
            raise ValueError(f"{self.path}: URDF target type must be auto|link")
        # _chain raises on an unknown link and on a cycle, and the kind check
        # is what evaluating a pose here would additionally have caught;
        # building the matrices only to discard them would put a full FK pass
        # on the per-frame path.
        for joint in self._chain(name):
            joint.require_supported()

    def forward(
        self, context: dict[str, float], positions: Mapping[str, float]
    ) -> None:
        context.clear()
        context.update({name: float(value) for name, value in positions.items()})

    def target_pose(
        self, context: dict[str, float], name: str, target_type: str
    ) -> np.ndarray:
        self.validate_target(name, target_type)
        return self.pose(name, context)

    def chain_targets(self, name: str, target_type: str) -> tuple[tuple[str, str], ...]:
        """Ordered link frames from the root down to ``name``, target last.

        Derived from the model rather than declared in config, so a changed
        ee_link moves the whole chain with it instead of drifting apart. The
        model is immutable after parsing, so the walk is memoized: the FK video
        asks for the same chain once per rendered frame.
        """
        cached = self._chain_targets.get((name, target_type))
        if cached is not None:
            return cached
        self.validate_target(name, target_type)
        links = [name] + [joint.parent for joint in self._chain(name)]
        targets = tuple((link, "link") for link in reversed(links))
        self._chain_targets[(name, target_type)] = targets
        return targets

    def _chain(self, link: str) -> list[Joint]:
        """Joints from ``link`` up to the root, child-first."""
        if link not in self.links:
            raise ValueError(f"URDF has no link {link!r}")
        chain: list[Joint] = []
        current = link
        seen: set[str] = set()
        while current in self.child_joint:
            if current in seen:
                raise ValueError(f"URDF cycle detected at link {current!r}")
            seen.add(current)
            joint = self.child_joint[current]
            chain.append(joint)
            current = joint.parent
        return chain

    def pose(self, link: str, positions: Mapping[str, float]) -> np.ndarray:
        chain = self._chain(link)
        result = np.eye(4, dtype=np.float64)
        for joint in reversed(chain):
            value = float(positions.get(joint.name, 0.0))
            if not math.isfinite(value):
                raise ValueError(f"joint {joint.name!r}: non-finite position")
            result = result @ joint.origin @ joint.motion(value)
        return result
