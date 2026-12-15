# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A display-only model of the local Revo3 URDF visuals, driven by the simulation's FK."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .hand import origin

LEFT_URDF = Path("revo3_system/urdf/revo3_left.urdf")


def visual_checkout(value):
    root = Path(value)
    if not (root / LEFT_URDF).is_file():
        raise argparse.ArgumentTypeError(f"expected a brainco-description checkout containing {LEFT_URDF} in {root}")
    return root


def _local_file(directory, filename):
    path = (directory / filename).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing Revo3 visual asset: {path}. See the sample README for the download steps.")
    return path


class VisualHand:
    def __init__(self, urdf, device):
        import trimesh

        root = ET.parse(urdf).getroot()
        materials = {m.attrib["name"]: m for m in root.findall("material")}
        self.links = []
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        for link in root.findall("link"):
            visuals = link.findall("visual")
            if not visuals:
                continue
            name = link.attrib["name"]
            self.links.append(name)
            body = builder.add_body(label=name, is_kinematic=True)
            for i, visual in enumerate(visuals):
                spec = visual.find("geometry/mesh")
                if spec is None:
                    raise ValueError(f"Expected a visual mesh for {name}, visual {i}")
                path = _local_file(urdf.parent, spec.attrib["filename"])
                material = visual.find("material")
                if material is not None and len(material) == 0:
                    material = materials.get(material.get("name"))
                color = None if material is None else material.find("color")
                rgba = np.fromstring(color.attrib["rgba"], sep=" ") if color is not None else np.ones(4)
                if rgba.shape != (4,) or not np.isfinite(rgba).all():
                    raise ValueError(f"Expected four finite material color components for {name}, visual {i}")
                tex = None if material is None else material.find("texture")
                texture = str(_local_file(urdf.parent, tex.attrib["filename"])) if tex is not None else None
                surface = trimesh.load_mesh(path)
                uvs = getattr(surface.visual, "uv", None)
                if texture is not None and uvs is None:
                    raise ValueError(f"Textured Revo3 mesh has no UV coordinates: {path}")
                mesh = newton.Mesh(
                    surface.vertices,
                    surface.faces.ravel(),
                    normals=surface.vertex_normals,
                    uvs=uvs,
                    texture=texture,
                    compute_inertia=False,
                )
                pose = origin(visual.find("origin"))
                builder.add_shape_mesh(
                    body,
                    mesh=mesh,
                    scale=np.fromstring(spec.get("scale", "1 1 1"), sep=" "),
                    xform=wp.transform(pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()),
                    color=tuple(rgba[:3]),
                    opacity=float(rgba[3]),
                    label=f"{name}_visual_{i}",
                    cfg=cfg,
                )
        if not self.links:
            raise ValueError(f"No Revo3 visual meshes in {urdf}")
        builder.add_ground_plane()
        self.model = builder.finalize(device=device)
        self.state = self.model.state()

    def update(self, transforms):
        poses = np.asarray([transforms[name] for name in self.links])
        quats = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
        self.state.body_q.assign(np.column_stack((poses[:, :3, 3], quats)).astype(np.float32))
