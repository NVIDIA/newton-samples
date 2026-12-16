# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace

import newton.viewer
import numpy as np
import pytest
import warp as wp
from PIL import Image

from examples.multiphysics.revo3_ycb_tactile_grasp.dynamics import FINGERS
from examples.multiphysics.revo3_ycb_tactile_grasp.visuals import Visuals


def test_null_never_requests_geometry():
    Visuals(newton.viewer.ViewerNull(), session=None, device="cpu").render()


@pytest.fixture
def scan(tmp_path, monkeypatch):
    folder = tmp_path / "013_fixture"
    folder.mkdir()
    (folder / "textured.obj").write_text(
        "mtllib scan.mtl\nusemtl scan\nv 0 0 0\nv .01 0 0\nv 0 .01 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"
    )
    (folder / "scan.mtl").write_text("newmtl scan\nmap_Kd texture_map.png\n")
    texture = folder / "texture_map.png"
    Image.new("RGB", (2, 2), "red").save(texture)
    monkeypatch.setitem(sys.modules, "revo3_grasp.paths", SimpleNamespace(HAND=tmp_path, YCB=tmp_path))
    return folder


def test_usd_snapshot_preserves_winding_uvs_and_deformation(tmp_path, monkeypatch, scan):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdShade

    # Synthetic, deliberately asymmetric fixtures: no download, GPU, or solver.
    points = np.array([[0.01, 0.01, 0], [0.03, 0.01, 0], [0.02, 0.04, 0]])
    faces = np.array([[0, 1, 2]])
    name = "right_index_DIP_link"
    rubber = "right_index_DIP_rubber_link"
    np.savez(
        tmp_path / "links.npz",
        **{f"verts/{n}": points for n in (name, rubber)},
        **{f"faces/{n}": faces for n in (name, rubber)},
    )

    # Reflection plus a quarter turn: passing this matrix straight to a
    # quaternion conversion either fails or points the link the wrong way.
    pose = np.array([[0, -1, 0, 0.03], [-1, 0, 0, 0.02], [0, 0, 1, 0.11], [0, 0, 0, 1.0]])
    positions = np.vstack([[-1, -1, -1], points])
    state = SimpleNamespace(particle_q=wp.array(positions, dtype=wp.vec3d, device="cpu"))
    session = SimpleNamespace(
        object_id=scan.name,
        object_to_world=np.eye(4),
        link_poses=lambda: {name: pose, rubber: pose},
        gel_surface=lambda finger: (np.array([3, 1, 2]), faces),
        ranges={"index": slice(1, 4)},
        hand=SimpleNamespace(state=state),
    )
    output = tmp_path / "grasp.usdc"
    with wp.ScopedDevice("cpu"):
        viewer = newton.viewer.ViewerUSD(str(output), fps=30)
        visuals = Visuals(viewer, session, "cpu")
        for i in range(2):
            pose[0, 3] += 0.002
            positions[3, 2] += 0.001
            state.particle_q.assign(positions)
            viewer.begin_frame(i / 30)
            visuals.render()
            viewer.end_frame()
        viewer.close()

    stage = Usd.Stage.Open(str(output))
    link = UsdGeom.Mesh.Get(stage, f"/root/hand/{name}/instance_0")
    assert link and not stage.GetPrimAtPath(f"/root/hand/{rubber}")
    assert link.ComputeVisibility(1.0) == UsdGeom.Tokens.inherited
    assert UsdGeom.Imageable.Get(stage, f"/root/geometry/{name}").ComputeVisibility(1.0) == UsdGeom.Tokens.invisible
    # The rigid triangle is only written once, but animates by its FK pose.
    assert link.GetPointsAttr().GetTimeSamples() == [0.0]
    assert link.GetOrderedXformOps()[0].GetTimeSamples() == [0.0, 1.0]
    mat = np.asarray(link.ComputeLocalToWorldTransform(1.0)).T
    local = np.asarray(link.GetPointsAttr().Get(1.0))[list(link.GetFaceVertexIndicesAttr().Get())]
    triangle = local @ mat[:3, :3].T + mat[:3, 3]
    np.testing.assert_allclose(triangle, (points @ pose[:3, :3].T + pose[:3, 3])[::-1], atol=1e-8)
    assert np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])[2] > 0
    gel = UsdGeom.Mesh.Get(stage, "/root/gels/index")
    assert gel.GetPointsAttr().GetTimeSamples() == [0.0, 1.0]
    assert gel.GetSubdivisionSchemeAttr().Get() == UsdGeom.Tokens.none
    np.testing.assert_allclose(gel.GetPointsAttr().Get(1.0), positions[[3, 1, 2]], atol=1e-8)
    assert not np.array_equal(gel.GetNormalsAttr().Get(0.0), gel.GetNormalsAttr().Get(1.0))
    obj = stage.GetPrimAtPath("/root/object/ycb_013_fixture/instance_0")
    assert len(UsdGeom.PrimvarsAPI(obj).GetPrimvar("st").Get()) == 3
    material, _ = UsdShade.MaterialBindingAPI(obj).ComputeBoundMaterial()
    shader = material.ComputeSurfaceSource()[0]
    sampler = shader.GetInput("diffuseColor").GetConnectedSource()[0]
    bound_texture = sampler.GetInput("file").Get()
    assert Path(bound_texture.resolvedPath) == scan / "texture_map.png"
    assert UsdGeom.Camera.Get(stage, "/root/GraspView")


def test_proxy_hand_uses_joint_poses_and_pad_centers(tmp_path, scan):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    poses = {"right_hand_base_link": np.eye(4)}
    for i, finger in enumerate(FINGERS):
        for j, joint in enumerate(("MCP", "PIP", "DIP")):
            pose = np.eye(4)
            pose[:3, 3] = (0, i * 0.02, j * 0.02)
            poses[f"right_{finger}_{joint}_link"] = pose
    positions = np.arange(30, dtype=float).reshape(10, 3) / 1000
    ranges = {f: slice(2 * i, 2 * i + 2) for i, f in enumerate(FINGERS)}
    # No links.npz or gel surface mesh is supplied to this renderer.
    state = SimpleNamespace(particle_q=wp.array(positions, dtype=wp.vec3d, device="cpu"))
    session = SimpleNamespace(
        object_id=scan.name,
        object_to_world=np.eye(4),
        link_poses=lambda: poses,
        hand=SimpleNamespace(state=state),
        ranges=ranges,
    )
    output = tmp_path / "proxy.usdc"
    with wp.ScopedDevice("cpu"):
        viewer = newton.viewer.ViewerUSD(str(output), fps=30)
        try:
            visuals = Visuals(viewer, session, "cpu", proxy_hand=True)
            for frame in range(2):
                positions[:, 0] += 0.001
                state.particle_q.assign(positions)
                poses["right_thumb_MCP_link"][0, 3] += 0.002
                viewer.begin_frame(frame / 30)
                visuals.render()
                viewer.end_frame()
        finally:
            viewer.close()
    stage = Usd.Stage.Open(str(output))
    assert stage.GetPrimAtPath("/root/object/ycb_013_fixture/instance_0")
    assert not stage.GetPrimAtPath("/root/hand") and not stage.GetPrimAtPath("/root/gels")
    pads = UsdGeom.PointInstancer.Get(stage, "/root/proxy/pads").GetPositionsAttr()
    np.testing.assert_allclose(pads.Get(1), [positions[ranges[f]].mean(axis=0) for f in FINGERS], atol=1e-8)
    assert not np.array_equal(pads.Get(0), pads.Get(1))
    for finger in FINGERS:
        for joint in ("MCP", "PIP", "DIP"):
            assert stage.GetPrimAtPath(f"/root/proxy/{finger}/{joint}/instance_0")
    thumb = UsdGeom.Xformable(stage.GetPrimAtPath("/root/proxy/thumb/MCP/instance_0"))
    thumb_pose = np.asarray(thumb.ComputeLocalToWorldTransform(1)).T
    np.testing.assert_allclose(thumb_pose[:3, 3], [0.004, 0.021, 0], atol=1e-7)
    np.testing.assert_allclose(thumb_pose[:3, 2], [0, 1, 0], atol=1e-6)
    assert not np.array_equal(thumb.ComputeLocalToWorldTransform(0), thumb.ComputeLocalToWorldTransform(1))
