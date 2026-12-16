# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import platform
import sys
from pathlib import Path

import newton
import numpy as np
import pytest
import warp as wp
from newton.viewer import ViewerNull, ViewerUSD

from examples.multiphysics.tabechef_kitchen import franka
from examples.multiphysics.tabechef_kitchen.arm_motion import FRAMES, OPEN_GOAL
from examples.multiphysics.tabechef_kitchen.example_tabechef_kitchen import Example
from examples.multiphysics.tabechef_kitchen.native import FPS, HANDOFF_DEG, NUM_FRAMES, Native


@pytest.fixture
def solver():
    # The project's dependency lock excludes the MuJoCo wheels on Windows ARM64.
    if sys.platform == "win32" and platform.machine().upper() == "ARM64":
        pytest.importorskip("mujoco")
        pytest.importorskip("mujoco_warp")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_default_franka_regrasps_and_opens_lid(device, request, solver):
    if device == "cuda:0":
        request.getfixturevalue("cuda_device")
    args = Example.create_parser().parse_args(["--viewer", "null", "--device", device])
    assert args.num_frames == FRAMES
    viewer = ViewerNull()
    try:
        ex = Example(viewer, args)
        sim = ex.sim
        assert isinstance(sim, franka.FrankaOpenBox)
        assert sim.model.joint_target_mode.numpy()[sim.hinge] == newton.JointTargetMode.NONE
        assert [sim.model.body_label[i] for i in (sim.left, sim.right)] == ["fr3/fr3_leftfinger", "fr3/fr3_rightfinger"]
        assert "counter_main_main_group_top_right_visual" in sim.model.shape_label
        assert (sim.graph is not None) == sim.device.is_cuda
        initial = sim.state.joint_q.numpy().copy()
        history = []
        for _ in range(FRAMES):
            ex.step()
            history.append(sim.stats.numpy().copy())
        ex.test_final()
        states = np.asarray(history)
        angle, left, right = states[:, :3].T
        np.testing.assert_allclose(angle[:30], 3, atol=0.05)
        np.testing.assert_array_equal(states[:30, 1:3], 0)
        # A loaded first patch, an unloaded transfer, and a pinch on a distinct patch.
        assert np.any((angle > 6.5) & (angle < 12) & (left < 0.01) & (right > 0.1))
        assert np.any((states[:, 4] > 0) & (states[:, 5] == 0) & (left + right < 0.01))
        following = (angle > 35) & (angle < 110)
        assert following.sum() >= 60
        assert np.min(states[following, 1:3]) > 0.1
        assert np.min(angle[-10:]) >= OPEN_GOAL and np.ptp(angle[-10:]) < 0.5
        np.testing.assert_allclose(angle[-1], np.degrees(sim.state.joint_q.numpy()[sim.hinge]), atol=1.0e-4)
        assert np.max(np.abs(sim.state.joint_q.numpy()[:7] - initial[:7])) > 0.5
    finally:
        viewer.close()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_without_finger_contacts_arm_cannot_open_lid(device, request, monkeypatch, solver):
    if device == "cuda:0":
        request.getfixturevalue("cuda_device")
    add_box = franka.add_box

    def exclude_fingers(b):
        lid, hinge = add_box(b)
        fingers = {b.body_label.index(f"fr3/fr3_{side}finger") for side in ("left", "right")}
        for i, body in enumerate(b.shape_body):
            if body in fingers:
                for j in b.body_shapes[lid]:
                    b.add_shape_collision_filter_pair(i, j)
        return lid, hinge

    monkeypatch.setattr(franka, "add_box", exclude_fingers)
    viewer = ViewerNull()
    try:
        sim = franka.FrankaOpenBox(viewer, device)
        initial = sim.state.joint_q.numpy().copy()
        for _ in range(FRAMES):
            sim.step()
        assert np.max(np.abs(sim.state.joint_q.numpy()[:7] - initial[:7])) > 0.05
        assert sim.tick.numpy()[0] == franka.PROBE_TICK
        assert sim.stats.numpy()[0] < HANDOFF_DEG
        np.testing.assert_array_equal(sim.stats.numpy()[1:], 0)
        with pytest.raises(AssertionError, match="finger contact"):
            sim.test_final()
    finally:
        viewer.close()


@pytest.fixture(scope="module")
def source():
    pytest.importorskip("pxr")
    from examples.multiphysics.tabechef_kitchen.assets import prepare_source

    if not os.environ.get("TABECHEF_SOURCE"):
        pytest.skip("Optional authored scene: supply TABECHEF_SOURCE to run this integration test")
    return prepare_source(handoff_only=True)


def test_repeated_box_import_preserves_decomposition(source):
    from pxr import Usd, UsdGeom, UsdPhysics

    from examples.multiphysics.tabechef_kitchen.original import _import_box

    path = source / "runtime/assets/objects/skill_task/hinged_box/object.usd"
    stage = Usd.Stage.Open(str(path))
    parts = {"part_0": (13, 95652), "part_1": (12, 92000)}
    with wp.ScopedDevice("cpu"):
        for _ in range(3):
            builder = newton.ModelBuilder()
            imported = _import_box(builder, path)
            assert builder.body_count == 2 and builder.shape_count == 27
            for link_path, body in imported["path_body_map"].items():
                name = Path(link_path).name
                n_hulls, n_faces = parts[name]
                visual = builder.shape_source[imported["path_shape_map"][f"{link_path}/{name}"]]
                assert len(visual.indices) == 3 * n_faces
                assert visual.uvs is not None
                assert Path(visual.texture) == path.parent / "textures/texture_base_color.png"
                hulls = [p for p in Usd.PrimRange(stage.GetPrimAtPath(link_path)) if p.HasAPI(UsdPhysics.CollisionAPI)]
                assert len(hulls) == n_hulls
                for prim in hulls:
                    shape = imported["path_shape_map"][str(prim.GetPath())]
                    assert builder.shape_type[shape] == newton.GeoType.CONVEX_MESH
                    assert builder.shape_body[shape] == body
                    assert builder.shape_material_mu[shape] == pytest.approx(0.3)
                    assert builder.shape_material_restitution[shape] == pytest.approx(0.3)
                    authored = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                    assert set(map(tuple, builder.shape_source[shape].vertices)) == set(map(tuple, authored))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("authored", [False, True], ids=["procedural", "original"])
def test_loaded_handoff_and_hold(device, request, authored, solver):
    source = request.getfixturevalue("source") if authored else None
    if device == "cuda:0":
        request.getfixturevalue("cuda_device")
    with wp.ScopedDevice(device):
        sample = Native(ViewerNull(), source, device)
        model = sample.model
        assert sample.opening_deg() == pytest.approx(3, abs=1e-4)
        assert model.body_mass.numpy()[sample.lid] == pytest.approx(0.05)
        assert model.joint_target_mode.numpy()[sample.hinge_dof] == newton.JointTargetMode.NONE
        assert model.joint_friction.numpy()[sample.hinge_dof] == pytest.approx(0.06)
        assert sample.lid_contact_force() == 0
        assert (sample.graph is not None) == sample.device.is_cuda
        with pytest.raises(AssertionError, match="120 frames"):
            sample.validate()
        initial_base = sample.state.body_q.numpy()[0].copy()
        np.testing.assert_allclose(initial_base[:3], [0.5, 0, 0.003], atol=1e-6)
        sample.render()
        angles, loads = [], []
        for _ in range(NUM_FRAMES):
            sample.step()
            angles.append(sample.opening_deg())
            loads.append(sample.lid_contact_force())
        sample.render()
        sample.validate()
        # The lid stays put until contact, then opens and remains supported
        # with an undriven hinge. No scene reload at the CLI duration boundary.
        np.testing.assert_allclose(angles[:15], 3, atol=0.02)
        np.testing.assert_array_equal(loads[:15], 0)
        assert sample.handoff_time < sample.sim_time
        assert min(angles[-6:]) >= HANDOFF_DEG
        assert min(loads[-6:]) > 0.05
        assert np.ptp(angles[-6:]) < 0.5
        # Cross-check the device reduction against the raw observable, independently
        # of the controller's handoff flag. Contacts with the tray must not count.
        c = sample.contacts
        n = int(c.rigid_contact_count.numpy()[0])
        a, b = c.rigid_contact_shape0.numpy()[:n], c.rigid_contact_shape1.numpy()[:n]
        owners = model.shape_body.numpy()
        pair = ((a == sample.finger_shape) & (owners[b] == sample.lid)) | (
            (b == sample.finger_shape) & (owners[a] == sample.lid)
        )
        forces = sample.observables.contact_f.numpy()[:n, :3][pair]
        expected = abs(np.einsum("ij,ij->i", forces, c.rigid_contact_normal.numpy()[:n][pair])).sum()
        assert loads[-1] == pytest.approx(expected, abs=1e-5)
        assert angles[-1] == pytest.approx(
            np.degrees(sample.state.joint_q.numpy()[sample.hinge_q]) - sample.closed_deg, abs=1e-4
        )
        np.testing.assert_allclose(sample.state.body_q.numpy()[0], initial_base, atol=1e-6)
        targets = sample.control.joint_target_q.numpy().copy()
        sample.step()
        np.testing.assert_array_equal(sample.control.joint_target_q.numpy(), targets)
        sample.validate()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def test_stationary_probe_cannot_open_lid(device, request, monkeypatch, solver):
    if device == "cuda:0":
        request.getfixturevalue("cuda_device")
    monkeypatch.setattr(Native, "_set_target", lambda self: None)
    with wp.ScopedDevice(device):
        sample = Native(ViewerNull(), None, device)
        for _ in range(NUM_FRAMES):
            sample.step()
        assert sample.opening_deg() == pytest.approx(3, abs=0.05)
        assert sample.lid_contact_force() == 0
        assert sample.handoff_time is None
        with pytest.raises(AssertionError, match="handoff"):
            sample.validate()


def test_usd_contains_original_moving_lid(source, tmp_path: Path, solver):
    from pxr import Usd, UsdGeom

    output = tmp_path / "open_box.usdc"
    with wp.ScopedDevice("cpu"):
        viewer = ViewerUSD(str(output), fps=FPS)
        try:
            sample = Native(viewer, source, "cpu")
            sample.render()
            for _ in range(NUM_FRAMES):
                sample.step()
            sample.render()
        finally:
            viewer.close()
    stage = Usd.Stage.Open(str(output))
    start, end = stage.GetStartTimeCode(), stage.GetEndTimeCode()
    assert end > start
    # Inspect the exported stage, not just the live state. A collider or a
    # re-created block does not have the original lid's 92,000 triangles.
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if len(mesh.GetFaceVertexCountsAttr().Get(start) or []) != 92000:
            continue
        xform = UsdGeom.Xformable(prim)
        if not np.allclose(xform.ComputeLocalToWorldTransform(start), xform.ComputeLocalToWorldTransform(end)):
            return
    pytest.fail("USD contains no animated instance of the original OpenBox lid")
