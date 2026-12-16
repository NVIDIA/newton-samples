# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Official Newton Assets FR3 and kitchen worktop with a passive hinged container."""

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .arm_motion import HINGE, LENGTH
from .simulation import set_hinge_friction

ASSET_REF = "50157c6f6a19a179d7205586a6609da84f01665c"


def _pose(pos):
    return wp.transform(pos, wp.quat_identity())


def add_kitchen(b):
    # Place the robot near the front of the counter with clearance for its elbow.
    # Keep the upper shelf, not the low shelf above the robot's working volume.
    import mujoco

    folder = newton.utils.download_asset("kitchen", ref=ASSET_REF)
    kitchen = mujoco.MjModel.from_xml_path(str(folder / "mjcf/kitchen.xml"))
    data = mujoco.MjData(kitchen)
    mujoco.mj_forward(kitchen, data)
    surface = "counter_main_main_group_top_right_visual"
    i = kitchen.geom(surface).id
    offset = np.array([0.55, 0.195, -kitchen.geom_size[i, 2]]) - data.geom_xpos[i]
    fixtures = (
        "counter_main_",
        "stack_3_",
        "stack_4_",
        "stack_5_",
        "stack_6_",
        "cab_main_",
        "shelves_main_group_shelf_1_",
        "wall_room_",
        "stovetop_main_",
        "hood_main_",
    )
    visual = b.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
    for i in range(kitchen.ngeom):
        name = kitchen.geom(i).name
        if not name.startswith(fixtures):
            continue
        if kitchen.geom_group[i] != 1 or kitchen.geom_rgba[i, 3] == 0:
            continue
        mat = kitchen.geom_matid[i]
        color = kitchen.mat_rgba[mat] if mat >= 0 else kitchen.geom_rgba[i]
        xf = wp.transform(data.geom_xpos[i] + offset, Rotation.from_matrix(data.geom_xmat[i].reshape(3, 3)).as_quat())
        if kitchen.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
            hx, hy, hz = kitchen.geom_size[i]
            b.add_shape_box(
                -1,
                xform=xf,
                hx=hx,
                hy=hy,
                hz=hz,
                color=tuple(color[:3]),
                cfg=None if name in (surface, "wall_room_g0_vis") else visual,
                label=name,
            )
        elif kitchen.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and name.startswith(("stovetop_main_", "hood_main_")):
            j = kitchen.geom_dataid[i]
            v, f = kitchen.mesh_vertadr[j], kitchen.mesh_faceadr[j]
            mesh = newton.Mesh(
                kitchen.mesh_vert[v : v + kitchen.mesh_vertnum[j]],
                kitchen.mesh_face[f : f + kitchen.mesh_facenum[j]].ravel(),
                compute_inertia=False,
            )
            b.add_shape_mesh(-1, mesh=mesh, xform=xf, cfg=visual, color=tuple(color[:3]), label=name)


def add_box(b):
    # The rim overhang leaves a finger-width of clearance under the front lip.
    base = b.add_link(label="KitchenBox")
    fixed = b.add_joint_fixed(-1, base, parent_xform=_pose((HINGE[0], 0, 0)))
    h = HINGE[2] - 0.010
    for x, y, z, hx, hy, hz in (
        (0, 0, 0.004, 0.10, 0.067, 0.004),
        (-0.096, 0, h / 2, 0.004, 0.067, h / 2),
        (0.096, 0, h / 2, 0.004, 0.067, h / 2),
        (0, -0.057, h / 2, 0.092, 0.004, h / 2),
        (0, 0.063, h / 2, 0.092, 0.004, h / 2),
    ):
        b.add_shape_box(base, xform=_pose((x, y, z)), hx=hx, hy=hy, hz=hz, color=(0.16, 0.46, 0.49))
    lid = b.add_link(label="PassiveLid")
    hinge = b.add_joint_revolute(
        base,
        lid,
        parent_xform=_pose((0, HINGE[1], HINGE[2])),
        axis=(-1, 0, 0),
        limit_lower=0,
        limit_upper=np.radians(132),
        friction=0.06,
        label="LidHinge",
    )
    b.add_articulation([fixed, hinge])
    b.joint_q[b.joint_q_start[hinge]] = np.radians(3)
    set_hinge_friction(b, hinge)
    b.add_shape_box(
        lid,
        xform=_pose((0, -LENGTH / 2, 0)),
        hx=0.11,
        hy=LENGTH / 2,
        hz=0.004,
        cfg=b.ShapeConfig(density=0.05 / (0.22 * LENGTH * 0.008), mu=0.85),
        color=(0.68, 0.82, 0.78),
        label="Lid",
    )
    return lid, hinge


def add_arm(b, urdf):
    b.add_urdf(str(urdf), floating=False, enable_self_collisions=False)
    b.joint_target_ke[:9] = [4000, 4000, 3200, 3200, 1000, 1000, 600, 4000, 4000]
    b.joint_target_kd[:9] = [145, 145, 100, 100, 45, 35, 25, 30, 30]
    # Gravity compensation for the robot only; weight and friction on the lid are real.
    b.custom_attributes["mujoco:gravcomp"].values = dict.fromkeys(range(b.body_count), 1.0)
    return tuple(b.body_label.index(f"fr3/fr3_{side}finger") for side in ("left", "right"))
