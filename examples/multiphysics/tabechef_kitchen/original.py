# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the optional authored OpenBox geometry and contact annotations."""

import json
from dataclasses import replace
from pathlib import Path

import newton
import numpy as np
import warp as wp
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from .procedural import HandoffScene


def _import_box(builder, path):
    stage = Usd.Stage.Open(str(path))
    # OpenUSD 26.03's _FinalizeCollisionDescs appends concurrently to a body's
    # collisions vector (https://github.com/PixarAnimationStudios/OpenUSD/pull/4002).
    # Exclude only the hulls; Newton still imports the joints, inertias and textured visuals.
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    imported = builder.add_usd(stage, ignore_paths=[str(p.GetPath()) for p in colliders], hide_collision_shapes=True)
    cache = UsdGeom.XformCache()
    for prim in colliders:
        link = prim.GetParent()
        while link and not link.HasAPI(UsdPhysics.RigidBodyAPI):
            link = link.GetParent()
        body = imported["path_body_map"][str(link.GetPath())]
        relative = Gf.Transform(cache.ComputeRelativeTransform(prim, link)[0])
        xform = wp.transform(relative.GetTranslation(), newton.usd.value_to_warp(relative.GetRotation().GetQuat()))
        material = UsdPhysics.MaterialAPI(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0])
        cfg = replace(
            builder.default_shape_cfg,
            density=0,  # The imported bodies already carry the authored mass properties.
            mu=material.GetDynamicFrictionAttr().Get(),
            restitution=material.GetRestitutionAttr().Get(),
            is_visible=False,
        )
        mesh = newton.usd.get_mesh(prim, compute_inertia=False, load_visual_materials=False)
        shape_path = str(prim.GetPath())
        imported["path_shape_map"][shape_path] = builder.add_shape_convex_hull(
            body,
            xform=xform,
            scale=relative.GetScale(),
            mesh=mesh.compute_convex_hull(),
            cfg=cfg,
            label=shape_path,
        )
    return imported


def _finger(builder, runtime, body):
    # OpenBox's franka_xensews_compliant.usda references this exact left-finger
    # mesh. Express it in GelSurface coordinates, the frame of the annotations.
    stage = Usd.Stage.Open(str(runtime / "third_party/xensews_sensor/assets/robots/flexiv/flexiv_tactile.usda"))
    root = "/Rizon4/left_finger/"
    cache = UsdGeom.XformCache()
    gel = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root + "GelSurface"))
    material = json.loads((runtime / "assets/embodiments/franka/xensews_physics.json").read_text())["material"]
    for group in ("visuals", "collisions"):
        prim = stage.GetPrimAtPath(root + group + "/finger/mesh")
        mesh = UsdGeom.Mesh(prim)
        relative = np.asarray(cache.GetLocalToWorldTransform(prim) * gel.GetInverse())
        vertices = np.asarray(mesh.GetPointsAttr().Get()) @ relative[:3, :3] + relative[3, :3]
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        if group == "collisions":
            cfg = builder.ShapeConfig(
                mu=material["friction"], ke=material["stiffness"], kd=material["damping"], gap=1e-4, is_visible=False
            )
            hull = newton.Mesh(vertices, faces.flatten()).compute_convex_hull()
            collider = builder.add_shape_convex_hull(body, mesh=hull, cfg=cfg, label="FingerCollider")
        else:
            cfg = builder.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False)
            for part in UsdGeom.Subset.GetAllGeomSubsets(mesh):
                subset = part.GetIndicesAttr().Get()
                bound = UsdShade.MaterialBindingAPI(part.GetPrim()).ComputeBoundMaterial()[0]
                color = bound.ComputeSurfaceSource("mdl")[0].GetInput("diffuse_color_constant").Get()
                skin = newton.Mesh(vertices, faces[np.asarray(subset)].flatten(), compute_inertia=False)
                builder.add_shape_mesh(
                    body, mesh=skin, cfg=cfg, color=tuple(color), label=f"XenseWS_{part.GetPrim().GetName()}"
                )
    return collider


def _contact_pose(info, annotation):
    """Return (x, y, z, roll) of a link-local gel annotation at its authored opening."""
    hinge = np.asarray(info["hinge_asset_m"])
    angle = np.radians(info["closed_joint_deg"] + annotation["annotation_open_deg"])
    rotate = Rotation.from_rotvec(angle * np.asarray(info["joint_axis_asset"]))
    pose = np.asarray(annotation["gel_pose_link"])
    point = info["initial_state"]["position"] + hinge + rotate.apply(pose[:3, 3] - hinge)
    orientation = rotate.as_matrix() @ pose[:3, :3]
    return np.r_[point, np.arctan2(orientation[2, 1], orientation[1, 1])]


def build_original(b, source):
    runtime = Path(source) / "runtime"
    folder = runtime / "assets/objects/skill_task/hinged_box"
    info = json.loads((folder / "property.json").read_text())
    annotations = {a["name"]: a for a in info["annotations"]["contacts"]}
    touch = _contact_pose(info, annotations["contact_1"])
    turn = _contact_pose(info, annotations["contact_2"])
    start = touch - [0, annotations["contact_1"]["precontact_distance_m"], 0, 0]
    # Gel +Y points towards the wrist; insert along -Y (towards the
    # fingertip), as the original probe_local_z follows TCP +Z.
    insert = turn - 0.012 * np.array([0, np.cos(turn[3]), np.sin(turn[3]), 0])
    lift = insert + [0, 0, 0.025, 0]
    # Short Cartesian version of skills/open_box.py: approach, turn, insert
    # up to 12 mm, then lift up to 25 mm. Hold the final target in the browser.
    imported = _import_box(b, folder / info["source"])
    hinge = imported["path_joint_map"][info["joint_path"]]
    lid = imported["path_body_map"][info["parts"]["lid"]["path"]]
    hinge_q = b.joint_q_start[hinge]
    hinge_dof = b.joint_qd_start[hinge]
    b.joint_q[hinge_q] = np.radians(info["closed_joint_deg"] + annotations["contact_1"]["annotation_open_deg"])
    # ActorPhysicsCfg scales the authored inertia with the lid mass.
    physics = info["physics"]
    mass = physics["mass_kg"][Path(info["parts"]["lid"]["path"]).name]
    scale = mass / b.body_mass[lid]
    b.body_mass[lid] = mass
    b.body_inv_mass[lid] = 1 / mass
    b.body_inertia[lid] *= scale
    b.body_inv_inertia[lid] *= 1 / scale
    joint = physics["joints"][Path(info["joint_path"]).name]
    b.joint_friction[hinge_dof] = joint["friction"]
    finger = b.add_link(label="XenseWS_LeftFinger")
    finger_shape = _finger(b, runtime, finger)
    # The collection's kitchen_refined preset centers this furniture
    # at x=0.555. The tabletop's collision surface is z=0.
    b.add_usd(
        str(runtime / "assets/scenes/white_stone_table/table_white_cloud.usda"),
        xform=wp.transform((0.555, 0, 0), wp.quat_identity()),
    )
    return HandoffScene(
        hinge,
        lid,
        finger,
        finger_shape,
        np.array([start, touch, turn, insert, lift]),
        (np.asarray(info["hinge_asset_m"]) + info["initial_state"]["position"])[1:],
        info["closed_joint_deg"],
        annotations["contact_1"]["annotation_open_deg"],
    )
