# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An open tray, passive lid and small spatula built entirely from Newton primitives."""

from dataclasses import dataclass

import numpy as np
import warp as wp


@dataclass
class HandoffScene:
    hinge: int
    lid: int
    probe: int
    collider: int
    poses: np.ndarray  # Five (x, y, z, roll) keyframes.
    hinge_yz: np.ndarray
    closed_deg: float = 0.0
    initial_open_deg: float = 3.0


def build_procedural(b):
    def pose(x, y, z):
        return wp.transform((x, y, z), wp.quat_identity())

    base = b.add_link(label="Tray")
    fixed = b.add_joint_fixed(-1, base, parent_xform=pose(0.5, 0, 0.003))
    enamel = (0.16, 0.46, 0.49)
    for x, y, z, hx, hy, hz in (
        (0, 0, 0.004, 0.098, 0.075, 0.004),
        (-0.094, 0, 0.059, 0.004, 0.075, 0.055),
        (0.094, 0, 0.059, 0.004, 0.075, 0.055),
        (0, -0.071, 0.059, 0.09, 0.004, 0.055),
        (0, 0.071, 0.059, 0.09, 0.004, 0.055),
    ):
        b.add_shape_box(base, xform=pose(x, y, z), hx=hx, hy=hy, hz=hz, color=enamel)

    lid = b.add_link(label="PassiveLid")
    hinge = b.add_joint_revolute(
        base,
        lid,
        parent_xform=pose(0, 0.09, 0.12),
        axis=(-1, 0, 0),
        limit_lower=0,
        limit_upper=np.pi / 2,
        friction=0.06,
        label="Hinge",
    )
    b.add_articulation([fixed, hinge])
    opening = np.radians(3.0)
    b.joint_q[b.joint_q_start[hinge]] = opening
    length, width, thickness = 0.19, 0.204, 0.008
    b.add_shape_box(
        lid,
        xform=pose(0, -length / 2, 0),
        hx=width / 2,
        hy=length / 2,
        hz=thickness / 2,
        cfg=b.ShapeConfig(density=0.05 / (length * width * thickness)),
        color=(0.68, 0.82, 0.78),
    )
    visual = b.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
    grip = (0.17, 0.21, 0.24)
    for x in (-0.021, 0.021):
        b.add_shape_box(lid, xform=pose(x, -length / 2, 0.010), hx=0.003, hy=0.004, hz=0.007, cfg=visual, color=grip)
    b.add_shape_box(lid, xform=pose(0, -length / 2, 0.019), hx=0.024, hy=0.005, hz=0.003, cfg=visual, color=grip)
    probe = b.add_link(label="Spatula")
    collider = b.add_shape_box(
        probe,
        hx=0.015,
        hy=0.012,
        hz=0.003,
        label="Blade",
        color=(0.83, 0.85, 0.87),
        cfg=b.ShapeConfig(mu=0.65, ke=3000, kd=25, gap=1e-4),
    )
    b.add_shape_box(
        probe,
        xform=pose(0, -0.042, 0),
        hx=0.009,
        hy=0.032,
        hz=0.005,
        cfg=visual,
        color=(0.9, 0.38, 0.12),
        label="Handle",
    )
    b.add_shape_box(
        -1,
        xform=pose(0.5, 0, -0.011),
        hx=0.27,
        hy=0.24,
        hz=0.011,
        cfg=visual,
        color=(0.43, 0.47, 0.51),
        label="Counter",
    )

    hinge_yz = np.array([0.09, 0.123])
    lip = hinge_yz + [-length * np.cos(opening), length * np.sin(opening)]
    touch = np.array([0.5, lip[0] - 0.012, lip[1] - thickness / 2 - 0.004, 0.0])
    start = touch - [0, 0.025, 0, 0]
    insert = touch + [0, 0.010, 0, 0]
    lift = insert + [0, 0, 0.025, 0]
    return HandoffScene(hinge, lid, probe, collider, np.array([start, touch, touch, insert, lift]), hinge_yz)
