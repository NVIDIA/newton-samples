# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 DavidLXu and contributors

"""Read the official URDF joint axes, limits and forward kinematics."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import sample_frame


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
        pending = []
        for j in root.findall("joint"):
            axis = j.find("axis")
            limit = j.find("limit")
            pending.append(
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
        moving = [j for j in pending if j["kind"] == "revolute"]
        self.names = [j["name"] for j in moving]
        self.limits = np.array([j["limits"] for j in moving])
        # URDF declaration order determines q columns, but needn't be topological.
        indices = {name: i for i, name in enumerate(self.names)}
        self._fk_order = []
        known = {"world"}
        while pending:
            ready = [j for j in pending if j["parent"] in known]
            if not ready:
                raise ValueError("URDF contains a disconnected or cyclic joint tree")
            for j in ready:
                self._fk_order.append((j, indices.get(j["name"])))
                known.add(j["child"])
                pending.remove(j)

    def fk(self, q):
        """All URDF link poses, meters, z-up. The wrist sits on a 22 mm pedestal."""
        q = np.asarray(q)
        if q.shape != (len(self.names),):
            raise ValueError("expected one angle per revolute joint")
        return {name: poses[0].copy() for name, poses in self._fk_frames(q[None]).items()}

    def _fk_frames(self, q):
        root = np.eye(4)
        root[2, 3] = 0.022
        transforms = {"world": np.broadcast_to(root, (len(q), 4, 4))}
        delta = np.tile(np.eye(4), (len(q), 1, 1))
        for joint, index in self._fk_order:
            child = transforms[joint["parent"]] @ joint["origin"]
            if index is not None:
                delta[:, :3, :3] = Rotation.from_rotvec(q[:, index, None] * joint["axis"]).as_matrix()
                child = child @ delta
            transforms[joint["child"]] = child
        return transforms

    def frame_kinematics(self, motion, times, previous_transforms, proxy_links, local_com, dt):
        """Sample each time in order, using the supplied prior pose for the first velocity.

        Returns the last (q, phase, link transforms), plus C-contiguous float32
        buffers [substep, proxy, component]: xyz/xyzw poses and world COM/angular velocities.
        """
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not times.size:
            raise ValueError("times must be a nonempty 1-D array")
        local_com = np.asarray(local_com)
        if local_com.shape != (len(proxy_links), 3):
            raise ValueError("local_com must contain one xyz offset per proxy link")
        q, phase = sample_frame(motion, times)
        transforms = self._fk_frames(q)

        # Include the actual previous pose even when seeking or switching motions.
        shape = (len(times), len(proxy_links))
        poses = np.empty((*shape, 7), dtype=np.float32)
        velocities = np.empty((*shape, 6), dtype=np.float32)
        if proxy_links:
            samples = np.empty((len(times) + 1, len(proxy_links), 4, 4))
            for i, name in enumerate(proxy_links):
                samples[0, i] = previous_transforms[name]
                samples[1:, i] = transforms[name]
            rotations = samples[:, :, :3, :3]
            com = np.einsum("snij,nj->sni", rotations, local_com) + samples[:, :, :3, 3]
            relative = rotations[1:] @ rotations[:-1].swapaxes(-2, -1)
            poses[..., :3] = samples[1:, :, :3, 3]
            poses[..., 3:] = Rotation.from_matrix(rotations[1:].reshape(-1, 3, 3)).as_quat().reshape(*shape, 4)
            velocities[..., :3] = np.diff(com, axis=0) / dt
            angular = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()
            velocities[..., 3:] = angular.reshape(*shape, 3) / dt
        last = {name: batch[-1].copy() for name, batch in transforms.items()}
        return q[-1].copy(), phase, last, poses, velocities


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
