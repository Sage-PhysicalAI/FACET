"""YAM forward kinematics rebuilt from the task MuJoCo scene."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from dap.annotations.robot_camera_calibration.projection import camera_extrinsic


class YamModel:
    """Load only the two visual arms and preserve the XML top-camera chain."""

    def __init__(self, scene: Path, mesh_dir: Path) -> None:
        """Build a kinematic model without unrelated task assets or actuators."""
        root = ET.parse(scene).getroot()
        compiler = root.find("compiler")
        compiler.set("meshdir", str(mesh_dir.resolve()))
        compiler.set("autolimits", "true")
        world = root.find("worldbody")
        for element in list(world):
            if element.get("name") not in {"left_arm", "right_arm", "gate_collision"}:
                world.remove(element)
        for parent in world.find("body[@name='gate_collision']").iter():
            for child in list(parent):
                if child.tag == "geom":
                    parent.remove(child)
        assets = root.find("asset")
        required_meshes = {geom.get('mesh') for geom in world.iter('geom') if geom.get('mesh')}
        for element in list(assets):
            if element.tag == "mesh" and element.get('name', Path(element.get('file', '')).stem) in required_meshes:
                element.set("file", Path(element.get("file")).name)
            elif element.tag != "material" or element.get("texture"):
                assets.remove(element)
        for tag in ("actuator", "sensor", "keyframe"):
            for element in root.findall(tag):
                root.remove(element)
        for element in root.iter("position"):
            element.attrib.pop("kv", None)
            element.attrib.pop("inheritrange", None)
        self.model = mujoco.MjModel.from_xml_string(
            ET.tostring(root, encoding="unicode")
        )
        self.data = mujoco.MjData(self.model)
        self.addresses = {}
        self.sites = []
        self.bases = []
        for side in ("left", "right"):
            names = [f"{side}_joint{i}" for i in range(1, 7)]
            names += [f"{side}_left_finger", f"{side}_right_finger"]
            self.addresses[side] = [
                int(self.model.jnt_qposadr[self.model.joint(name).id]) for name in names
            ]
            self.sites.append(self.model.site(f"{side}_grasp_site").id)
            self.bases.append(self.model.body(f"{side}_arm").id)
        self.geoms = []
        self.local_vertices = []
        faces, vertex_arm, distal = [], [], []
        offset = 0
        distal_roots = [
            self.model.body(f"{side}_link_5").id for side in ("left", "right")
        ]
        for geom in range(self.model.ngeom):
            body = int(self.model.geom_bodyid[geom])
            arm = next(
                (
                    i
                    for i, base in enumerate(self.bases)
                    if self.is_descendant(body, base)
                ),
                None,
            )
            if (
                arm is None
                or self.model.geom_group[geom] != 2
                or self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
            ):
                continue
            mesh = int(self.model.geom_dataid[geom])
            start = int(self.model.mesh_vertadr[mesh])
            vertices = self.model.mesh_vert[
                start : start + self.model.mesh_vertnum[mesh]
            ].copy()
            face_start = int(self.model.mesh_faceadr[mesh])
            faces.append(
                self.model.mesh_face[
                    face_start : face_start + self.model.mesh_facenum[mesh]
                ]
                + offset
            )
            vertex_arm.extend([arm] * len(vertices))
            distal.extend([self.is_descendant(body, distal_roots[arm])] * len(vertices))
            self.geoms.append(geom)
            self.local_vertices.append(vertices)
            offset += len(vertices)
        self.faces = np.concatenate(faces).astype(np.int32)
        self.vertex_arm = np.asarray(vertex_arm)
        self.distal = np.asarray(distal)
        mujoco.mj_forward(self.model, self.data)
        camera = self.model.camera("top").id
        world_camera = np.eye(4)
        world_camera[:3, :3] = self.data.cam_xmat[camera].reshape(3, 3)
        world_camera[:3, 3] = self.data.cam_xpos[camera]
        self.prior = camera_extrinsic(world_camera)
        self.world_bases = []
        for base in self.bases:
            transform = np.eye(4)
            transform[:3, :3] = self.data.xmat[base].reshape(3, 3)
            transform[:3, 3] = self.data.xpos[base]
            self.world_bases.append(transform)

    def is_descendant(self, body: int, ancestor: int) -> bool:
        """Check ancestry without relying on link numbering."""
        while body:
            if body == ancestor:
                return True
            body = int(self.model.body_parentid[body])
        return False

    def set_state(self, states: dict[str, np.ndarray], index: int) -> None:
        """Replay measured joints and normalized gripper opening, without dynamics."""
        for side in ("left", "right"):
            opening = float(states[f"{side}_gripper"][index]) * 0.0475
            self.data.qpos[self.addresses[side]] = np.r_[
                states[f"{side}_joint"][index], opening, -opening
            ]
        mujoco.mj_forward(self.model, self.data)

    def vertices(self) -> np.ndarray:
        """Return visual mesh vertices in the XML world frame at current state."""
        return np.concatenate(
            [
                vertices @ self.data.geom_xmat[geom].reshape(3, 3).T
                + self.data.geom_xpos[geom]
                for geom, vertices in zip(self.geoms, self.local_vertices)
            ]
        ).astype(np.float32)

    def endpoints(self) -> np.ndarray:
        """Return two grasp-site points, one per arm; not the inter-arm midpoint."""
        return self.data.site_xpos[self.sites].copy()
