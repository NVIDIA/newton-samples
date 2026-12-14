# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 DavidLXu and contributors

"""Read the official URDF joint axes, limits and forward kinematics."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def origin(element):
    t = np.eye(4)
    if element is not None:
        t[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        t[:3, :3] = Rotation.from_euler("xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return t


class Hand:
    def __init__(self, path):
        self.path = Path(path)
        self.side = "left"
        if not self.path.exists():
            raise FileNotFoundError(f"Missing official model: {path}. Pass --urdf with the path to revo3_left.urdf.")
        root = ET.parse(self.path).getroot()
        self.joints = []
        for j in root.findall("joint"):
            axis = j.find("axis")
            limit = j.find("limit")
            self.joints.append(
                {
                    "name": j.get("name"),
                    "kind": j.get("type"),
                    "parent": j.find("parent").get("link"),
                    "child": j.find("child").get("link"),
                    "origin": origin(j.find("origin")),
                    "axis": np.fromstring(axis.get("xyz"), sep=" ") if axis is not None else np.zeros(3),
                    "limits": (float(limit.get("lower")), float(limit.get("upper"))) if limit is not None else (0, 0),
                }
            )
        self.moving = [j for j in self.joints if j["kind"] == "revolute"]
        self.names = [j["name"] for j in self.moving]
        self.limits = np.array([j["limits"] for j in self.moving])

    def fk(self, q):
        """All URDF link poses, meters, z-up. The wrist sits on a 22 mm pedestal."""
        angles = dict(zip(self.names, q, strict=True))
        transforms = {"world": np.eye(4)}
        transforms["world"][2, 3] = 0.022
        pending = list(self.joints)
        while pending:
            ready = [j for j in pending if j["parent"] in transforms]
            if not ready:
                raise ValueError("URDF contains a disconnected or cyclic joint tree")
            for j in ready:
                delta = np.eye(4)
                if j["kind"] == "revolute":
                    delta[:3, :3] = Rotation.from_rotvec(j["axis"] * angles[j["name"]]).as_matrix()
                transforms[j["child"]] = transforms[j["parent"]] @ j["origin"] @ delta
                pending.remove(j)
        return transforms


def default_urdf():
    """Cache only the pinned kinematic description. The collision proxies need no meshes."""
    import hashlib
    import os
    import tempfile
    from urllib.request import urlopen

    revision = "6db7e2ed1d864ee0a3ab6ff62d43a303787137f6"
    digest = "504517a002925fab3a21e9ea3807f1599d8ffef57af05073e379ac31348978cf"
    directory = Path(os.environ.get("NEWTON_CACHE_PATH", Path.home() / ".cache" / "newton")) / "brainco" / revision
    path = directory / "revo3_left.urdf"
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    url = f"https://raw.githubusercontent.com/BrainCoTech/brainco-description/{revision}/revo3_system/urdf/{path.name}"
    with urlopen(url, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("BrainCo URDF checksum mismatch")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)
    return path
