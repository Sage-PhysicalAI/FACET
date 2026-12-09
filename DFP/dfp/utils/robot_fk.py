"""Format-neutral robot model source resolution and FK backend contract."""

from __future__ import annotations

import hashlib
import posixpath
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Mapping, Protocol, Sequence

import numpy as np

ModelFormat = Literal["urdf", "mjcf"]
TargetType = Literal["auto", "link", "body", "site"]


class RobotFKModel(Protocol):
    model_format: ModelFormat

    def create_context(self) -> Any: ...
    def validate_joint_names(self, names: Sequence[str]) -> None: ...
    def validate_target(self, name: str, target_type: TargetType) -> None: ...
    def validate_joints_affect_target(
        self, names: Sequence[str], target: str, target_type: TargetType
    ) -> None: ...
    def chain_targets(
        self, name: str, target_type: TargetType
    ) -> tuple[tuple[str, TargetType], ...]: ...
    def forward(self, context: Any, positions: Mapping[str, float]) -> None: ...
    def target_pose(
        self, context: Any, name: str, target_type: TargetType
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class ResolvedModelSource:
    path: Path
    model_format: ModelFormat
    sha256: str
    dependencies: tuple[Path, ...]


def _root_name(path: Path) -> str:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as error:
        raise ValueError(f"{path}: cannot parse robot XML: {error}") from error
    return str(root.tag).rsplit("}", 1)[-1]


def _detect_format(path: Path) -> ModelFormat:
    root = _root_name(path)
    if root == "robot":
        return "urdf"
    if root == "mujoco":
        return "mjcf"
    raise ValueError(f"{path}: unsupported XML root {root!r}; expected robot|mujoco")


def _mjcf_xml_dependencies(main: Path) -> dict[str, tuple[Path, bytes]]:
    entries: dict[str, tuple[Path, bytes]] = {}
    active: list[Path] = []
    # MuJoCo resolves every <include file=...>, nested ones included, against
    # the directory of the main MJCF file. Walking them relative to the
    # including file instead would hash XML the compiler never reads.
    main_dir = main.resolve().parent

    def visit(path: Path, logical_name: str) -> None:
        logical_name = posixpath.normpath(logical_name)
        resolved = path.resolve()
        if resolved in active:
            chain = " -> ".join(str(item) for item in [*active, resolved])
            raise ValueError(f"{main}: MJCF include cycle: {chain}")
        if logical_name in entries:
            raise ValueError(f"{main}: duplicate MJCF include path {logical_name!r}")
        if not resolved.is_file():
            raise FileNotFoundError(f"{main}: MJCF include does not exist: {resolved}")
        payload = resolved.read_bytes()
        try:
            root = ET.fromstring(payload)
        except ET.ParseError as error:
            raise ValueError(
                f"{resolved}: cannot parse MJCF dependency: {error}"
            ) from error
        entries[logical_name] = (resolved, payload)
        active.append(resolved)
        for include in root.iter("include"):
            filename = include.attrib.get("file")
            if not filename:
                raise ValueError(f"{resolved}: MJCF include is missing file")
            visit(main_dir / filename, str(PurePosixPath(filename)))
        active.pop()

    visit(main, "<main>")
    return entries


def _mjcf_digest(entries: dict[str, tuple[Path, bytes]]) -> str:
    digest = hashlib.sha256()
    for logical_name in sorted(entries):
        payload = entries[logical_name][1]
        label = logical_name.encode("utf-8")
        digest.update(len(label).to_bytes(8, "big"))
        digest.update(label)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def resolve_model_source(
    path: str | Path,
    requested_format: str = "auto",
    expected_sha256: str | None = None,
) -> ResolvedModelSource:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"FK model does not exist: {resolved}")
    if requested_format not in ("auto", "urdf", "mjcf"):
        raise ValueError(
            f"model_format must be auto|urdf|mjcf, got {requested_format!r}"
        )
    detected = _detect_format(resolved)
    if requested_format != "auto" and requested_format != detected:
        raise ValueError(
            f"{resolved}: requested {requested_format} but XML root is {_root_name(resolved)}"
        )
    if detected == "urdf":
        dependencies = (resolved,)
        actual = hashlib.sha256(resolved.read_bytes()).hexdigest()
    else:
        entries = _mjcf_xml_dependencies(resolved)
        dependencies = tuple(entries[key][0] for key in sorted(entries))
        actual = _mjcf_digest(entries)
    if expected_sha256 is not None and expected_sha256 != actual:
        raise ValueError(
            f"FK model sha256 mismatch for {resolved}: "
            f"expected {expected_sha256}, got {actual}"
        )
    return ResolvedModelSource(resolved, detected, actual, dependencies)


def load_robot_model(path: str | Path, model_format: ModelFormat) -> RobotFKModel:
    if model_format not in ("urdf", "mjcf"):
        raise ValueError(f"unsupported resolved model format {model_format!r}")
    if not Path(path).is_file():
        raise FileNotFoundError(f"FK model does not exist: {path}")
    if model_format == "urdf":
        from .urdf_fk import URDFModel

        return URDFModel(path)
    try:
        from .mjcf_fk import MJCFModel
    except ModuleNotFoundError as error:
        # mujoco is an optional dependency; only MJCF models need it.
        raise ValueError(
            f"MJCF model {path} needs the optional mujoco dependency: "
            f"pip install 'data-filter-pipeline[mjcf]' ({error})"
        ) from error
    return MJCFModel(path)
