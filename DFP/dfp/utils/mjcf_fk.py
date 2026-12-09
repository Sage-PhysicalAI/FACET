"""Official MuJoCo-backed forward kinematics for MJCF models."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import mujoco
import numpy as np

from .robot_fk import TargetType
from .urdf_fk import transform


class MJCFModel:
    model_format = "mjcf"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        try:
            self.model = mujoco.MjModel.from_xml_path(str(self.path))
        except Exception as error:
            raise ValueError(
                f"{self.path}: MuJoCo failed to compile MJCF: {error}"
            ) from error
        self._joint_qpos_addresses: dict[str, int] = {}
        # Name -> id resolution and the body walk are pure functions of the
        # compiled model, and the FK video repeats both once per rendered
        # frame, so both are memoized for the model's lifetime.
        self._targets: dict[tuple[str, str], tuple[str, int]] = {}
        self._chain_targets: dict[
            tuple[str, str], tuple[tuple[str, TargetType], ...]
        ] = {}

    def create_context(self) -> mujoco.MjData:
        return mujoco.MjData(self.model)

    def _joint_id(self, name: str) -> int:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"{self.path}: MJCF has no joint {name!r}")
        return int(joint_id)

    def validate_joint_names(self, names: Sequence[str]) -> None:
        invalid: list[str] = []
        for name in names:
            joint_id = self._joint_id(name)
            # MuJoCo enum equality may reject NumPy scalars in tuple membership.
            joint_type = int(self.model.jnt_type[joint_id])
            if joint_type not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                invalid.append(name)
                continue
            self._joint_qpos_addresses[name] = int(self.model.jnt_qposadr[joint_id])
        if invalid:
            raise ValueError(
                f"{self.path}: mapped MJCF joints must be scalar hinge/slide: "
                f"{invalid}"
            )

    def _target(self, name: str, target_type: TargetType) -> tuple[str, int]:
        cached = self._targets.get((name, target_type))
        if cached is None:
            cached = self._resolve_target(name, target_type)
            self._targets[(name, target_type)] = cached
        return cached

    def _resolve_target(self, name: str, target_type: TargetType) -> tuple[str, int]:
        if target_type == "link":
            raise ValueError(f"{self.path}: MJCF target type cannot be link")
        if target_type in ("body", "site"):
            obj = (
                mujoco.mjtObj.mjOBJ_BODY
                if target_type == "body"
                else mujoco.mjtObj.mjOBJ_SITE
            )
            item_id = mujoco.mj_name2id(self.model, obj, name)
            if item_id < 0:
                raise ValueError(f"{self.path}: MJCF has no {target_type} {name!r}")
            return target_type, int(item_id)
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        found = [
            kind
            for kind, item_id in (("body", body_id), ("site", site_id))
            if item_id >= 0
        ]
        if not found:
            raise ValueError(f"{self.path}: MJCF has no body or site {name!r}")
        if len(found) > 1:
            raise ValueError(f"{self.path}: ambiguous MJCF target {name!r}: {found}")
        return (found[0], int(body_id if found[0] == "body" else site_id))

    def validate_target(self, name: str, target_type: TargetType) -> None:
        self._target(name, target_type)

    def _ancestor_bodies(self, body_id: int) -> set[int]:
        ancestors: set[int] = set()
        current = int(body_id)
        while current not in ancestors:
            ancestors.add(current)
            current = int(self.model.body_parentid[current])
        return ancestors

    def validate_joints_affect_target(
        self, names: Sequence[str], target: str, target_type: TargetType
    ) -> None:
        """Reject mapped joints that cannot move ``target``.

        ``forward`` writes qpos for every mapped joint regardless of where it
        sits in the tree, so a joint outside the target's ancestor chain leaves
        the pose constant instead of raising.
        """
        kind, item_id = self._target(target, target_type)
        body_id = (
            int(self.model.site_bodyid[item_id]) if kind == "site" else int(item_id)
        )
        ancestors = self._ancestor_bodies(body_id)
        unused = sorted(
            name
            for name in names
            if int(self.model.jnt_bodyid[self._joint_id(name)]) not in ancestors
        )
        if unused:
            raise ValueError(
                f"{self.path}: mapped MJCF joints do not move {target!r}: {unused}"
            )

    def chain_targets(
        self, name: str, target_type: TargetType
    ) -> tuple[tuple[str, TargetType], ...]:
        """Ordered frames from the model root down to ``name``, target last.

        MuJoCo body 0 is the world body, not a robot frame, so it is left out.
        """
        cached = self._chain_targets.get((name, target_type))
        if cached is not None:
            return cached
        kind, item_id = self._target(name, target_type)
        body_id = (
            int(self.model.site_bodyid[item_id]) if kind == "site" else int(item_id)
        )
        chain: list[int] = []
        current = body_id
        while current > 0:
            chain.append(current)
            parent = int(self.model.body_parentid[current])
            if parent == current:
                break
            current = parent
        targets: list[tuple[str, TargetType]] = []
        for body in reversed(chain):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
            if body_name is None:
                # target_pose addresses frames by name, so an unnamed link would
                # silently drop out of the chain and shorten the drawn skeleton.
                raise ValueError(
                    f"{self.path}: body {body} on the chain to {name!r} is unnamed"
                )
            targets.append((body_name, "body"))
        if kind == "site":
            targets.append((name, "site"))
        self._chain_targets[(name, target_type)] = tuple(targets)
        return tuple(targets)

    def forward(self, context: mujoco.MjData, positions: Mapping[str, float]) -> None:
        np.copyto(context.qpos, self.model.qpos0)
        for name, raw_value in positions.items():
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError(f"joint {name!r}: non-finite position")
            if name not in self._joint_qpos_addresses:
                self.validate_joint_names([name])
            context.qpos[self._joint_qpos_addresses[name]] = value
        # target_pose only reads xpos/xmat/site_xpos/site_xmat, all of which
        # mj_kinematics computes; mj_forward would additionally run the whole
        # dynamics pipeline (mass matrix, collisions, constraints, sensors) per
        # frame and discard every bit of it.
        mujoco.mj_kinematics(self.model, context)

    def target_pose(
        self, context: mujoco.MjData, name: str, target_type: TargetType
    ) -> np.ndarray:
        kind, item_id = self._target(name, target_type)
        if kind == "body":
            return transform(
                context.xmat[item_id].reshape(3, 3),
                context.xpos[item_id],
            )
        return transform(
            context.site_xmat[item_id].reshape(3, 3),
            context.site_xpos[item_id],
        )
