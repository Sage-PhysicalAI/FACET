"""URDF visual-mesh silhouettes, rasterized on CPU in the calibrated camera.

Implements the triangle-mask approach of the reference implementation's second
check, using the pipeline's existing URDF kinematics and camera conventions.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ..utils.urdf_fk import URDFModel, _vector, rpy_matrix, transform


def rasterize(vertices, faces, camera, mask):
    """Clip triangles at the near plane before drawing their projected union."""
    from PIL import ImageDraw

    rotation = camera.world_rot @ np.diag([1.0, -1.0, -1.0])
    points = (vertices - camera.world_pos) @ rotation
    draw = ImageDraw.Draw(mask)
    near = 1e-6
    faces = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
    triangles = points[faces]
    in_front = triangles[:, :, 2] >= near
    # Most robot triangles lie entirely in front of the camera. Project those
    # together; only triangles crossing the near plane need polygon clipping.
    visible = in_front.all(axis=1)
    projected = triangles[visible]
    uv = projected[:, :, :2] / projected[:, :, 2, None]
    uv = uv * [camera.fx, camera.fy] + [camera.cx, camera.cy]
    for polygon in uv.tolist():
        draw.polygon([tuple(v) for v in polygon], fill=1)
    for triangle in triangles[in_front.any(axis=1) & ~visible]:
        polygon = []
        for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
            if a[2] >= near:
                polygon.append(a)
            if (a[2] >= near) != (b[2] >= near):
                polygon.append(a + (b - a) * ((near - a[2]) / (b[2] - a[2])))
        if len(polygon) < 3:
            continue
        p = np.asarray(polygon)
        uv = p[:, :2] / p[:, 2, None]
        uv = uv * [camera.fx, camera.fy] + [camera.cx, camera.cy]
        # Pillow clips polygons to the canvas; do not discard triangles whose
        # vertices are outside the frame but whose interior covers the robot.
        draw.polygon([tuple(v) for v in uv], fill=1)


class RobotProjector:
    def __init__(self, path, root_link, joint_names, package_dirs=None):
        import trimesh

        self.model = URDFModel(path)
        self.root_link = root_link
        self.model.validate_target(root_link, "link")
        self.model.validate_joint_names(joint_names)
        self.meshes = []
        used = set()
        tree = ET.parse(path).getroot()
        self._joint_limits = {
            j.attrib["name"]: j.find("limit") for j in tree.findall("joint")
        }
        self._gripper_specs = {}
        if tree.findall("joint/mimic"):
            raise ValueError(
                "URDF mimic joints are unsupported; expand them into explicit mapped joints"
            )
        for link in tree.findall("link"):
            name = link.attrib["name"]
            chain = self.model._chain(name)
            if name != root_link and root_link not in [j.parent for j in chain]:
                continue
            for joint in chain:
                if joint.kind != "fixed":
                    used.add(joint.name)
            for visual in link.findall("visual"):
                geometry = visual.find("geometry")
                mesh = geometry.find("mesh") if geometry is not None else None
                if mesh is None:
                    raise ValueError(
                        "Video-state projection requires URDF visual meshes"
                    )
                filename = mesh.attrib["filename"]
                if filename.startswith("package://"):
                    package, relative = filename[len("package://") :].split("/", 1)
                    if package not in (package_dirs or {}):
                        raise ValueError(f"Missing package_dirs mapping for {package}")
                    target = Path(package_dirs[package]) / relative
                else:
                    target = Path(path).parent / filename
                loaded = trimesh.load_mesh(target, process=False)
                if not isinstance(loaded, trimesh.Trimesh) or not len(loaded.faces):
                    raise ValueError(f"Expected triangle mesh: {target}")
                origin = visual.find("origin")
                attrs = {} if origin is None else origin.attrib
                tf = transform(
                    rpy_matrix(_vector(attrs.get("rpy"), 3, [0.0, 0.0, 0.0])),
                    _vector(attrs.get("xyz"), 3, [0.0, 0.0, 0.0]),
                )
                scale = _vector(mesh.get("scale"), 3, [1.0, 1.0, 1.0])
                vertices = np.asarray(loaded.vertices) * scale
                vertices = vertices @ tf[:3, :3].T + tf[:3, 3]
                if not np.isfinite(vertices).all():
                    raise ValueError(f"Nonfinite mesh vertices: {target}")
                self.meshes.append((name, vertices, np.asarray(loaded.faces)))
        if not self.meshes:
            raise ValueError("URDF has no visual meshes below root_link")
        if used != set(joint_names):
            raise ValueError(
                f"Map every movable joint below root_link; expected {sorted(used)}"
            )

    def render(self, positions, base, camera):
        from PIL import Image

        mask = Image.new("L", (camera.width, camera.height))
        root_inverse = np.linalg.inv(self.model.pose(self.root_link, positions))
        for name, vertices, faces in self.meshes:
            tf = base @ root_inverse @ self.model.pose(name, positions)
            world = vertices @ tf[:3, :3].T + tf[:3, 3]
            rasterize(world, faces, camera, mask)
        return np.asarray(mask, dtype=bool)

    def validate_gripper_joints(self, joint_names):
        """Prepare swept finger regions without depending on recorded opening.

        A bounded prismatic finger translates its entire mesh between two
        endpoints. Their projected bounding rectangle covers every opening.
        Other mechanisms need an explicit envelope implementation, not a guess.
        """
        key = tuple(joint_names)
        if key in self._gripper_specs:
            return
        self.model.validate_joint_names(joint_names)
        specs = []
        selected = set(joint_names)
        for joint_name in joint_names:
            joint = self.model.joints[joint_name]
            limit = self._joint_limits[joint_name]
            if joint.kind != "prismatic" or limit is None:
                raise ValueError("gripper_joints require bounded prismatic joints")
            bounds = [float(limit.get(k, "nan")) for k in ("lower", "upper")]
            if not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError("gripper_joints require finite ordered URDF limits")
            meshes = []
            for name, vertices, _ in self.meshes:
                chain = {j.name for j in self.model._chain(name)}
                if len(chain & selected) > 1:
                    raise ValueError("nested gripper_joints are unsupported")
                if joint_name in chain:
                    meshes.append((name, vertices))
            if not meshes:
                raise ValueError(f"gripper joint {joint_name!r} has no visual meshes")
            specs.append((joint_name, bounds, meshes))
        self._gripper_specs[key] = specs

    def gripper_region(self, positions, base, camera, joint_names, margin_px=2):
        """Ignore the full opening range on both masks, including unseen fingers."""
        self.validate_gripper_joints(joint_names)
        mask = np.zeros((camera.height, camera.width), dtype=bool)
        rotation = camera.world_rot @ np.diag([1.0, -1.0, -1.0])
        root_inverse = np.linalg.inv(self.model.pose(self.root_link, positions))
        for joint_name, bounds, meshes in self._gripper_specs[tuple(joint_names)]:
            projected = []
            for bound in bounds:
                q = dict(positions, **{joint_name: bound})
                for name, vertices in meshes:
                    tf = base @ root_inverse @ self.model.pose(name, q)
                    world = vertices @ tf[:3, :3].T + tf[:3, 3]
                    projected.append((world - camera.world_pos) @ rotation)
            points = np.concatenate(projected)
            front = points[:, 2] >= 1e-6
            if not front.any():
                continue
            if not front.all():
                # A swept volume crossing the pinhole has no bounded image
                # rectangle. Mark the frame unavailable through min_area.
                return np.ones_like(mask)
            uv = points[:, :2] / points[:, 2, None]
            uv = uv * [camera.fx, camera.fy] + [camera.cx, camera.cy]
            lo = np.floor(uv.min(axis=0)) - margin_px
            hi = np.ceil(uv.max(axis=0)) + margin_px + 1
            lo = np.clip(lo, [0, 0], [camera.width, camera.height]).astype(int)
            hi = np.clip(hi, [0, 0], [camera.width, camera.height]).astype(int)
            mask[lo[1] : hi[1], lo[0] : hi[0]] = True
        return mask
