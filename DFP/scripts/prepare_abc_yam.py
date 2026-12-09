"""Fetch the pinned ABC YAM meshes and convert its visual MJCF tree to URDF.

This is intentionally specific to the checked ABC asset, not a general MJCF
converter. Physics/collision/actuator elements are not needed for silhouettes.
"""

from pathlib import Path
import argparse
import hashlib
import math
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

COMMIT = "6bc6586721cf0c409ccee80f675a28de9b9b2f5e"
BASE = f"https://raw.githubusercontent.com/amazon-far/abc/{COMMIT}/assets/put_bottles/assets/i2rt_yam"
SOURCE_SHA256 = "a797c4c27d1c074eb24b04d9cf13cef9a66589f135ebf35bb22f2be3b86f7d28"


def origin(element, source):
    q = np.fromstring(source.get("quat", "1 0 0 0"), sep=" ")
    w, x, y, z = q / np.linalg.norm(q)
    # All transforms in the pinned asset are nonsingular quaternion poses.
    r00, r10 = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
    r20, r21, r22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    pitch = math.atan2(-r20, math.hypot(r00, r10))
    if math.hypot(r00, r10) < 1e-10:
        r01, r11 = 2 * (x * y - w * z), 1 - 2 * (x * x + z * z)
        roll, yaw = 0.0, math.atan2(-r01, r11)
    else:
        roll, yaw = math.atan2(r21, r22), math.atan2(r10, r00)
    ET.SubElement(
        element,
        "origin",
        xyz=source.get("pos", "0 0 0"),
        rpy=" ".join(format(v, ".17g") for v in (roll, pitch, yaw)),
    )


def convert(source):
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("ABC YAM source checksum mismatch")
    tree = ET.fromstring(source)
    robot = ET.Element("robot", name="abc_yam_visual")

    def body(node, parent=None):
        name = node.attrib["name"]
        link = ET.SubElement(robot, "link", name=name)
        for geom in node.findall("geom"):
            if geom.get("class") != "visual":
                continue
            visual = ET.SubElement(link, "visual")
            origin(visual, geom)
            geometry = ET.SubElement(visual, "geometry")
            ET.SubElement(
                geometry, "mesh", filename=f"assets/{geom.attrib['mesh']}.stl"
            )
        if parent is not None:
            joint = node.find("joint")
            kind = (
                "fixed"
                if joint is None
                else ("prismatic" if joint.get("class") == "finger" else "revolute")
            )
            entry = ET.SubElement(
                robot,
                "joint",
                name=f"fixed_{name}" if joint is None else joint.attrib["name"],
                type=kind,
            )
            ET.SubElement(entry, "parent", link=parent)
            ET.SubElement(entry, "child", link=name)
            origin(entry, node)
            if joint is not None:
                ET.SubElement(entry, "axis", xyz="0 0 1")
                lo, hi = joint.attrib["range"].split()
                ET.SubElement(
                    entry, "limit", lower=lo, upper=hi, effort="100", velocity="10"
                )
        for child in node.findall("body"):
            body(child, name)

    body(tree.find("worldbody/body"))
    ET.indent(robot)
    return ET.tostring(robot, encoding="utf-8", xml_declaration=True)


def prepare(destination):
    destination.mkdir(parents=True, exist_ok=True)

    def download(relative):
        target = destination / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"{BASE}/{relative}", timeout=120) as response:
                data = response.read()
            temp = target.with_suffix(target.suffix + ".tmp")
            temp.write_bytes(data)
            temp.replace(target)
        return target.read_bytes()

    source = download("yam.xml")
    urdf = convert(source)
    download("LICENSE")
    for mesh in ET.fromstring(source).findall("asset/mesh"):
        download("assets/" + mesh.attrib["file"])
    (destination / "yam.urdf").write_bytes(urdf)
    print(destination / "yam.urdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets/robot_models/yam",
    )
    prepare(parser.parse_args().output)
