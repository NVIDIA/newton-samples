# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse

import newton
import numpy as np
import pytest
import warp as wp

from examples.multiphysics.industrial_lamination import example_industrial_lamination as demo


def test_lamination_is_discoverable():
    from examples import get_examples

    assert get_examples()["industrial_lamination"] == demo.__name__


@pytest.mark.parametrize("value", ["-0.01", "0.01", "0.03", "0.08", "nan", "inf", "abc"])
def test_unsupported_roller_clearance_is_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError, match="roller clearance must be 0"):
        demo.parse_roller_clearance(value)


@pytest.mark.parametrize("value", ["0", "0.0", "0.10"])
def test_supported_roller_clearance(value):
    assert demo.parse_roller_clearance(value) in (0.0, demo.NO_CONTACT_CLEARANCE)


def test_windshield_triangles_face_outward():
    vertices, indices = demo.grid_mesh(np.linspace(demo.X0, demo.X1, 7), np.linspace(demo.Y0, demo.Y1, 9))
    triangles = vertices[indices.reshape(-1, 3)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert np.all(normals[:, 2] > 0), "Collision surface must face the roller"
    raised, raised_indices = demo.grid_mesh(
        np.linspace(demo.X0, demo.X1, 7), np.linspace(demo.Y0, demo.Y1, 9), offset=0.0008
    )
    np.testing.assert_array_equal(raised_indices, indices)
    np.testing.assert_allclose(raised[:, :2], vertices[:, :2])
    np.testing.assert_allclose(raised[:, 2] - vertices[:, 2], 0.0008, atol=3e-8)


def test_roller_tetrahedra_fill_cylinder_without_inversion():
    vertices, indices = demo.roller_mesh()
    tets = vertices[indices]
    volumes = (
        np.linalg.det(np.stack((tets[:, 1] - tets[:, 0], tets[:, 2] - tets[:, 0], tets[:, 3] - tets[:, 0]), axis=-1))
        / 6.0
    )
    assert np.all(volumes > 0), "VBD requires nondegenerate, consistently oriented tetrahedra"
    assert volumes.sum() == pytest.approx(np.pi * demo.RADIUS**2 * demo.WIDTH, rel=0.02)
    np.testing.assert_allclose(np.ptp(vertices[:, 1]), demo.WIDTH)
    assert np.max(np.linalg.norm(vertices[:, [0, 2]], axis=1)) == pytest.approx(demo.RADIUS)


@pytest.mark.cuda
def test_headless_ten_second_laminate_completeness(cuda_device, monkeypatch):
    from types import SimpleNamespace

    from newton.viewer import ViewerNull

    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    example = demo.Example(ViewerNull(), SimpleNamespace(roller_clearance=0.0))
    np.testing.assert_array_equal(example.attachment.numpy(), 0.0)
    example.render()

    for _ in range(int(10.0 / example.frame_dt)):
        example.step()

    # Measure completion over the whole laminate, not only the active lane.
    adhered = np.mean(example.attachment.numpy() >= 0.999)
    assert adhered > demo.MIN_TEN_SECOND_COVERAGE, f"Only {adhered:.2%} of the windshield bonded after 10 s"
    assert example.clock.numpy()[2] > 1.0, "Roller did not advance along the first lane"
    example.render()
    example.test_final()


@pytest.mark.cuda
def test_public_contact_wrench_sign_offset_filter_and_stale_rows(cuda_device):
    # Two rigid-capacity rows precede the soft rows. Torque and tangential
    # force must not contribute to compressive normal load.
    wrenches = wp.array(
        [
            [0, 0, -999, 0, 0, 0],
            [0, 0, -999, 0, 0, 0],
            [3, 4, -10, 100, 200, 300],
            [0, 0, -20, 0, 0, 0],
            [0, 0, 5, 0, 0, 0],
            [0, 0, -99, 0, 0, 0],
        ],
        dtype=wp.spatial_vector,
    )
    count = wp.array([3], dtype=int)
    shapes = wp.array([7, 8, 7, 7], dtype=int)
    normals = wp.array([[0, 0, 1]] * 4, dtype=wp.vec3)
    forces = wp.full(4, 123.0, dtype=float)
    wp.launch(demo.read_contact_forces, 4, [count, shapes, normals, wrenches, 2, 7, forces])
    np.testing.assert_array_equal(forces.numpy(), [10, 0, 0, 0])
    count.zero_()
    wp.launch(demo.read_contact_forces, 4, [count, shapes, normals, wrenches, 2, 7, forces])
    np.testing.assert_array_equal(forces.numpy(), 0)


@pytest.mark.cuda
def test_vbd_observables_feed_bonding_inside_cuda_graph(cuda_device):
    builder = newton.ModelBuilder()
    glass = builder.add_ground_plane()
    builder.add_particle(pos=wp.vec3(0.54, 0.0, 0.045), vel=wp.vec3(), mass=1.0, radius=0.05)
    builder.color()
    model = builder.finalize()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver = demo.SolverVBD(model)
    observables = solver.observables(kinds={solver.ObservableKind.CONTACT_F}, contacts=contacts)
    state_in, state_out = model.state(), model.state()
    forces = wp.zeros(contacts.soft_contact_max)
    pressure = wp.zeros(demo.NX * demo.NY)
    bond = wp.zeros_like(pressure)
    dose = wp.full(demo.NX * demo.NY, 5000.0)

    with wp.ScopedCapture() as capture:
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, 1.0 / 480, observables=observables)
        wp.launch(
            demo.read_contact_forces,
            contacts.soft_contact_max,
            [
                contacts.soft_contact_count,
                contacts.soft_contact_shape,
                contacts.soft_contact_normal,
                observables.contact_f,
                contacts.rigid_contact_max,
                glass,
                forces,
            ],
        )
        pressure.zero_()
        wp.launch(
            demo.distribute_pressure,
            contacts.soft_contact_max,
            [contacts.soft_contact_count, contacts.soft_contact_body_pos, forces, pressure],
        )
        wp.launch(demo.update_attachment, demo.NX * demo.NY, [pressure, bond, dose, 1.0 / 480])
    wp.capture_launch(capture.graph)
    assert contacts.soft_contact_count.numpy()[0] > 0
    assert forces.numpy().sum() > 0
    assert pressure.numpy().max() > 200
    assert bond.numpy().max() > 0
    # Replay with a separated particle: exported forces and pressure must clear,
    # while the persistent bond field remains unchanged.
    before = bond.numpy().copy()
    state_in.particle_q.assign(np.array([[0.54, 0, 1]], dtype=np.float32))
    state_in.particle_qd.zero_()
    wp.capture_launch(capture.graph)
    assert not observables.contact_f.numpy().any()
    assert not forces.numpy().any()
    assert not pressure.numpy().any()
    np.testing.assert_array_equal(bond.numpy(), before)


@pytest.mark.cuda
def test_contact_pressure_is_local_and_conserves_force(cuda_device):
    count = wp.array([1], dtype=int)
    points = wp.array([wp.vec3(0.54, 0.0, 0.32)], dtype=wp.vec3)
    forces = wp.array([10.0], dtype=float)
    pressure = wp.zeros(demo.NX * demo.NY, dtype=float)
    wp.launch(demo.distribute_pressure, 1, [count, points, forces, pressure])
    p = pressure.numpy().reshape(demo.NX, demo.NY)
    x = np.linspace(demo.X0, demo.X1, demo.NX)[:, None]
    y = np.linspace(demo.Y0, demo.Y1, demo.NY)[None, :]
    dx = (demo.X1 - demo.X0) / (demo.NX - 1)
    dy = (demo.Y1 - demo.Y0) / (demo.NY - 1)
    areas = dx * dy * np.sqrt(1 + (x - 0.68) ** 2 + (1.1 * y) ** 2)
    assert np.sum(p * areas) == pytest.approx(10.0, rel=1e-5)
    assert np.all(p[(x - 0.54) ** 2 + y**2 > 0.0121**2] == 0)
    # An inactive/stale contact buffer must never contribute pressure.
    count.zero_()
    pressure.zero_()
    wp.launch(demo.distribute_pressure, 1, [count, points, forces, pressure])
    assert np.all(pressure.numpy() == 0)


@pytest.mark.cuda
def test_attachment_retains_bond_without_pressure_and_saturates(cuda_device):
    bond = wp.array([0.0, 0.5, 0.0, 0.99], dtype=float)
    pressure = wp.array([0.0, 0.0, 200.0, 20200.0], dtype=float)
    dose = wp.full(4, 10000.0, dtype=float)
    wp.launch(demo.update_attachment, 4, [pressure, bond, dose, 1.0])
    np.testing.assert_allclose(bond.numpy(), [0.0, 0.5, 0.0, 1.0])


@pytest.mark.cuda
def test_raster_turns_have_no_position_jump(cuda_device):
    stats = wp.zeros(3, dtype=float)
    position = wp.zeros(1, dtype=wp.vec3)
    rotation = wp.zeros(1, dtype=wp.vec4)
    # Both sides of every pass/turn boundary, including the cycle wrap.
    for lane in range(demo.LANES):
        for boundary in (
            lane * (demo.PASS_TIME + demo.TURN_TIME) + demo.PASS_TIME,
            demo.CYCLE_TIME if lane == demo.LANES - 1 else (lane + 1) * (demo.PASS_TIME + demo.TURN_TIME),
        ):
            positions = []
            for offset in (-1e-4, 1e-4):
                clock = wp.array([10.0, -1.0, boundary + offset, 1.0, 1.0, 0.0], dtype=float)
                wp.launch(demo.trajectory, 1, [clock, stats, 0.0, position, rotation])
                positions.append(position.numpy()[0])
            assert np.linalg.norm(positions[1] - positions[0]) < 0.0001


@pytest.mark.cuda
def test_tougher_patch_requires_repeated_pressure(cuda_device):
    bond = wp.zeros(2, dtype=float)
    pressure = wp.array([20200.0, 20200.0], dtype=float)
    dose = wp.array([20000.0, 60000.0], dtype=float)
    wp.launch(demo.update_attachment, 2, [pressure, bond, dose, 1.0])
    np.testing.assert_allclose(bond.numpy(), [1.0, 1.0 / 3.0])
    for _ in range(2):
        wp.launch(demo.update_attachment, 2, [pressure, bond, dose, 1.0])
    np.testing.assert_allclose(bond.numpy(), [1.0, 1.0])


@pytest.mark.cuda
def test_hud_integrates_laminate_force(cuda_device):
    count = wp.array([1], dtype=int)
    points = wp.array([wp.vec3(0.54, 0.0, 0.32)], dtype=wp.vec3)
    forces = wp.array([10.0], dtype=float)
    pressure = wp.zeros(demo.NX * demo.NY, dtype=float)
    bond = wp.zeros_like(pressure)
    uvs = wp.zeros(demo.NX * demo.NY, dtype=wp.vec2)
    stats = wp.zeros(5, dtype=float)
    wp.launch(demo.distribute_pressure, 1, [count, points, forces, pressure])
    wp.launch(demo.update_display, demo.NX * demo.NY, [bond, pressure, uvs, stats])
    assert stats.numpy()[3] == pytest.approx(10.0, rel=1e-5)
    pressure.zero_()
    stats.zero_()
    wp.launch(demo.update_display, demo.NX * demo.NY, [bond, pressure, uvs, stats])
    np.testing.assert_array_equal(stats.numpy()[2:], 0.0)


@pytest.mark.cuda
def test_force_graphic_preserves_load_and_pressure_peaks(cuda_device):
    pressure = wp.zeros(demo.NX * demo.NY, dtype=float)
    wp.launch(
        demo.distribute_pressure,
        1,
        [
            wp.array([1], dtype=int),
            wp.array([wp.vec3(0.54, 0.0, 0.32)], dtype=wp.vec3),
            wp.array([10.0], dtype=float),
            pressure,
        ],
    )
    body = wp.array([wp.transform_identity()], dtype=wp.transform)
    strips, footprint = wp.zeros(12), wp.zeros(16 * 14)
    wp.launch(demo.reduce_force_graphic, demo.NX * demo.NY, [pressure, body, 0, strips, footprint])
    assert strips.numpy().sum() == pytest.approx(10.0, rel=1e-5)
    expected = pressure.numpy().reshape(16, 8, 14, 8).max(axis=(1, 3))
    np.testing.assert_array_equal(footprint.numpy().reshape(16, 14), expected)
    pressure.zero_()
    strips.zero_()
    footprint.zero_()
    wp.launch(demo.reduce_force_graphic, demo.NX * demo.NY, [pressure, body, 0, strips, footprint])
    assert not strips.numpy().any()
    assert not footprint.numpy().any()


@pytest.mark.cuda
def test_rolling_waits_for_sustained_settled_contact(cuda_device):
    clock = wp.array([demo.APPROACH_TIME, -1.0, 0.0, 0.0, 0.0, 10.0], dtype=float)
    stats = wp.array([0.0, 0.0, 0.0, 10.0, 0.0], dtype=float)
    speed = wp.array([0.05], dtype=float)
    for _ in range(120):
        wp.launch(demo.advance_path, 1, [clock, stats, speed, 0.0, 1.0 / 60.0])
    assert clock.numpy()[2] == 0  # A fixed delay cannot bypass continued bouncing.
    speed.zero_()
    for _ in range(30):
        wp.launch(demo.advance_path, 1, [clock, stats, speed, 0.0, 1.0 / 60.0])
    assert clock.numpy()[4] == 0
    stats.assign(np.array([0, 0, 0, 100, 0], dtype=np.float32))
    wp.launch(demo.advance_path, 1, [clock, stats, speed, 0.0, 1.0 / 60.0])
    assert clock.numpy()[3] == 0  # A force spike restarts the quiet interval.
    for _ in range(61):
        wp.launch(demo.advance_path, 1, [clock, stats, speed, 0.0, 1.0 / 60.0])
    assert clock.numpy()[4] == 1
    assert clock.numpy()[2] > 0


@pytest.mark.cuda
def test_settling_requires_contact(cuda_device):
    clock = wp.array([demo.APPROACH_TIME, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    stats, speed = wp.zeros(5), wp.zeros(1)
    for _ in range(120):
        wp.launch(demo.advance_path, 1, [clock, stats, speed, 0.0, 1.0 / 60.0])
    assert clock.numpy()[4] == 0
    assert clock.numpy()[2] == 0


@pytest.mark.cuda
def test_no_contact_clearance_advances_without_load(cuda_device):
    clock = wp.array([demo.APPROACH_TIME, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    stats, speed = wp.zeros(5), wp.zeros(1)
    for _ in range(61):
        wp.launch(demo.advance_path, 1, [clock, stats, speed, demo.NO_CONTACT_CLEARANCE, 1.0 / 60.0])
    assert clock.numpy()[4] == 1.0
    assert clock.numpy()[2] > 0.0


@pytest.mark.cuda
def test_compact_tool_reaches_entire_windshield_path(cuda_device):
    from types import SimpleNamespace

    from newton.viewer import ViewerNull

    example = demo.Example(ViewerNull(), SimpleNamespace(roller_clearance=0.0))
    assert example.model.joint_coord_count == 6
    # The baked tool frame must match the attachment site in the pinned USD.
    site = next(i for i, label in enumerate(example.model.shape_label) if label.endswith("/attachment_site"))
    assert example.model.shape_body.numpy()[site] == example.wrist
    flange = wp.transform(*example.model.shape_transform.numpy()[site])
    # USD transform composition can leave roundoff in nominally zero components.
    np.testing.assert_allclose(
        wp.transform_get_translation(flange), wp.transform_get_translation(demo.TOOL_FRAME), atol=1e-7
    )
    assert abs(np.dot(wp.transform_get_rotation(flange), wp.transform_get_rotation(demo.TOOL_FRAME))) > 0.99999
    for path_time in np.linspace(0.0, demo.CYCLE_TIME, 49):
        example.clock.assign(np.array([10.0, -1.0, path_time, 1.0, 1.0, 0.0], dtype=np.float32))
        wp.launch(demo.trajectory, 1, [example.clock, example.stats, 0.0, example.target_p, example.target_r])
        example.ik_solver.step(example.ik_q, example.ik_q, iterations=100)
        newton.eval_fk(example.model, example.ik_q.flatten(), example.model.joint_qd, example.state_0)
        wrist = wp.transform(*example.state_0.body_q.numpy()[example.wrist])
        center = np.asarray(wp.transform_point(wrist * demo.TOOL_FRAME, demo.TOOL_OFFSET))
        error = np.linalg.norm(center - example.target_p.numpy()[0])
        tool_rotation = np.asarray(wp.transform_get_rotation(wrist * demo.TOOL_FRAME))
        assert abs(np.dot(tool_rotation, example.target_r.numpy()[0])) > 0.99999
        assert error < 0.002, f"Unreachable roller target at path time {path_time:.2f}: {error:.4f} m"


@pytest.mark.cuda
def test_captured_demo_establishes_contact_and_starts_bonding(cuda_device):
    from types import SimpleNamespace

    from newton.viewer import ViewerNull

    example = demo.Example(ViewerNull(), SimpleNamespace(roller_clearance=0.0))
    assert example.graph is not None
    np.testing.assert_array_equal(example.attachment.numpy(), 0.0)

    def step_until_path(target, max_frames):
        for _ in range(max_frames):
            example.step()
            if example.clock.numpy()[2] >= target:
                return
        pytest.fail(f"Path did not reach {target:.2f} s within {max_frames} frames")

    step_until_path(1.0, 900)
    clock = example.clock.numpy()
    assert clock[4] == 1.0, "Roller never established sustained, settled contact"
    assert clock[2] >= 1.0, "Captured controller did not start the raster"
    assert example.stats.numpy()[3] > 1.0
    assert example.attachment.numpy().max() >= 0.999
    assert example.contacts.soft_contact_count.numpy()[0] < example.contacts.soft_contact_max
    example.test_final()
    # Sample the transfer after lift and before lowering, regardless of settle time.
    step_until_path(demo.PASS_TIME + demo.LIFT_TIME, 900)
    assert example.stats.numpy()[3] == 0.0
    bond = example.attachment.numpy().copy()
    for _ in range(15):
        example.step()
    np.testing.assert_array_equal(example.attachment.numpy(), bond)
    step_until_path(demo.PASS_TIME + demo.TURN_TIME + 1.0, 900)
    assert example.clock.numpy()[2] > demo.PASS_TIME + demo.TURN_TIME
    assert example.clock.numpy()[4] == 1.0
    assert example.stats.numpy()[3] > 1.0


@pytest.mark.cuda
@pytest.mark.parametrize("lane", [0, demo.LANES - 1])
def test_transfer_lifts_before_moving_and_lowers_at_next_lane(cuda_device, lane):
    stats, position, rotation = wp.zeros(5), wp.zeros(1, dtype=wp.vec3), wp.zeros(1, dtype=wp.vec4)
    start = lane * (demo.PASS_TIME + demo.TURN_TIME) + demo.PASS_TIME
    duration = demo.RETURN_TIME if lane == demo.LANES - 1 else demo.TURN_TIME

    def target(t):
        clock = wp.array([10.0, -1.0, t, 0.0, 1.0, 0.0], dtype=float)
        wp.launch(demo.trajectory, 1, [clock, stats, 0.0, position, rotation])
        return position.numpy()[0].copy()

    down = target(start)
    raised = target(start + demo.LIFT_TIME)
    before_lower = target(start + duration - demo.LOWER_TIME)
    landed = target(start + duration)
    assert np.linalg.norm(raised - down) == pytest.approx(demo.TRANSFER_LIFT, abs=1e-5)
    assert np.linalg.norm(before_lower - landed) == pytest.approx(demo.TRANSFER_LIFT, abs=1e-5)
    # The departure and arrival segments follow the local normal, without sliding.
    lift_direction = (raised - down) / np.linalg.norm(raised - down)
    assert np.linalg.norm(np.cross(target(start + demo.LIFT_TIME / 2) - down, lift_direction)) < 1e-5
    lower_direction = (before_lower - landed) / np.linalg.norm(before_lower - landed)
    assert np.linalg.norm(np.cross(target(start + duration - demo.LOWER_TIME / 2) - landed, lower_direction)) < 1e-5
    assert np.linalg.norm(before_lower - raised) > 0.05


@pytest.mark.cuda
@pytest.mark.parametrize("boundary", [demo.PASS_TIME + demo.TURN_TIME, demo.CYCLE_TIME])
def test_each_landing_rearms_the_contact_settling_gate(cuda_device, boundary):
    dt = 1.0 / 60.0
    clock = wp.array([30.0, -1.0, boundary - dt / 2, 1.0, 1.0, 100.0], dtype=float)
    stats = wp.array([0, 0, 0, 100, 0], dtype=float)
    speed = wp.array([0.1], dtype=float)
    wp.launch(demo.advance_path, 1, [clock, stats, speed, 0.0, dt])
    assert clock.numpy()[2] == pytest.approx(boundary)
    assert clock.numpy()[4] == 0
    for _ in range(120):
        wp.launch(demo.advance_path, 1, [clock, stats, speed, 0.0, dt])
    assert clock.numpy()[2] == pytest.approx(boundary)
    speed.zero_()
    for _ in range(61):
        wp.launch(demo.advance_path, 1, [clock, stats, speed, 0.0, dt])
    assert clock.numpy()[4] == 1
    assert clock.numpy()[2] > boundary
