# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pressure-activated windshield laminate, UR5e + tetrahedral roller + VBD.

uv run -m examples industrial_lamination --device cuda:0 --viewer gl

The film is a conformal coating, not a free cloth/peel simulation. Its local
bond fraction integrates contact pressure above 200 Pa, saturating after a
spatially varying 5–40 kPa.s dose. These illustrative adhesive parameters are not calibrated.
The roller's driven hub is pinned to the simulated wrist (one-way coupling);
its rubber tetrahedra deform and contact the windshield in VBD. Newton 1.7
exports the contact wrenches through its public CONTACT_F observable. A Warp
kernel maps their compressive normal forces into the laminate pressure field.
All control, IK, contact-force sampling, and bonding run in a CUDA graph.
"""

import argparse
import math
import time
from collections import deque

import newton
import newton.utils
import numpy as np
import warp as wp
from newton import ik
from newton.solvers import SolverVBD
from scipy.spatial import Delaunay

import examples

NX, NY = 128, 112
X0, X1 = 0.32, 0.76
Y0, Y1 = -0.28, 0.28
RADIUS, WIDTH = 0.025, 0.18
HUB_RADIUS = 0.01
APPROACH_TIME = 2.5
SETTLING_TIME_PER_LANE = 1.0  # Continuous quiet contact required after each landing (seconds).
LIFT_TIME, LOWER_TIME, TRANSFER_LIFT = 0.75, 1.75, 0.035
LANES, PASS_TIME, TURN_TIME, RETURN_TIME = 8, 9.0, 4.0, 8.0
CYCLE_TIME = LANES * (PASS_TIME + TURN_TIME) + RETURN_TIME - TURN_TIME
NO_CONTACT_CLEARANCE = 0.10
MIN_TEN_SECOND_COVERAGE = 0.01
# Newton assets revision fixes the USD geometry, physics, and flange frame together.
ROBOT_ASSET_REVISION = "0deda9b1a68d1c202a6115a78ce0ff61ac861e00"
# UR5e attachment_site: flange is 10 cm along wrist +Y, facing +Y.
TOOL_FRAME = wp.transform(wp.vec3(0.0, 0.1, 0.0), wp.quat(-0.70710678, 0.0, 0.0, 0.70710678))
TOOL_OFFSET = wp.vec3(0.0, 0.0, 0.10)


@wp.func
def ease(t: float):
    t = wp.clamp(t, 0.0, 1.0)
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


@wp.func
def surface_z(x: float, y: float):
    return 0.32 + 0.14 * (x - 0.54) - 0.5 * (x - 0.54) ** 2.0 - 0.55 * y * y


@wp.func
def surface_normal(x: float, y: float):
    return wp.normalize(wp.vec3(x - 0.54 - 0.14, 1.1 * y, 1.0))


@wp.kernel
def trajectory(
    clock: wp.array[float],
    stats: wp.array[float],
    clearance: float,
    target_p: wp.array[wp.vec3],
    target_r: wp.array[wp.vec4],
):
    if stats[1] >= float(NX * NY) and clock[1] < 0.0:
        clock[1] = clock[0]
    t = clock[2] % CYCLE_TIME
    lane = wp.min(int(t / (PASS_TIME + TURN_TIME)), LANES - 1)
    elapsed = t - float(lane) * (PASS_TIME + TURN_TIME)
    u = wp.min(elapsed / PASS_TIME, 1.0)
    # Ease into and out of each stroke, with zero speed at the lane changes.
    u = u * u * (3.0 - 2.0 * u)
    x = X0 + (X1 - X0) * u
    if lane % 2 != 0:
        x = X1 - (X1 - X0) * u
    y = Y0 + 0.025 + (Y1 - Y0 - 0.05) * float(lane) / float(LANES - 1)
    lift = 0.04 * (1.0 - ease(clock[0] / APPROACH_TIME))
    if elapsed > PASS_TIME:
        duration = TURN_TIME
        if lane == LANES - 1:
            duration = RETURN_TIME
        transfer = elapsed - PASS_TIME
        # Lift along the surface normal, translate while clear, then lower.
        move_time = duration - LIFT_TIME - LOWER_TIME
        blend = ease((transfer - LIFT_TIME) / move_time)
        next_y = Y0 + 0.025 + (Y1 - Y0 - 0.05) * float((lane + 1) % LANES) / float(LANES - 1)
        y += (next_y - y) * blend
        lift += TRANSFER_LIFT * ease(transfer / LIFT_TIME)
        lift -= TRANSFER_LIFT * ease((transfer - duration + LOWER_TIME) / LOWER_TIME)
    if clock[1] >= 0.0:
        blend = wp.min((clock[0] - clock[1]) / 1.5, 1.0)
        lift += 0.06 * blend * blend * (3.0 - 2.0 * blend)
    n = surface_normal(x, y)
    tx = wp.normalize(wp.vec3(1.0, 0.0, 0.14 - (x - 0.54)))
    ty = wp.cross(n, tx)
    rotation = wp.quat_from_matrix(wp.matrix_from_cols(tx, -ty, -n))
    # Lean the holder around the roller axle to keep the arm away from reach
    # limits. The cylindrical roller's axis remains tangent to the glass.
    lean = (2.0 * (x - X0) / (X1 - X0) - 1.0) * (wp.pi / 3.0)
    rotation = rotation * wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), lean)
    center = wp.vec3(x, y, surface_z(x, y)) + n * (RADIUS - 0.001 + lift + clearance)
    target_p[0] = center
    target_r[0] = wp.vec4(rotation[0], rotation[1], rotation[2], rotation[3])


@wp.kernel
def measure_motion(velocity: wp.array[wp.vec3], speed: wp.array[float]):
    wp.atomic_max(speed, 0, wp.length(velocity[wp.tid()]))


@wp.kernel
def advance_path(clock: wp.array[float], stats: wp.array[float], speed: wp.array[float], clearance: float, dt: float):
    # Require a continuous quiet second, not just a fixed pause or one quiet frame.
    load = stats[3]
    if clock[0] >= APPROACH_TIME and clock[4] == 0.0:
        stable = speed[0] < 0.012 and wp.abs(load - clock[5]) < wp.max(5.0, 0.05 * load)
        if stable and (load > 1.0 or clearance == NO_CONTACT_CLEARANCE):
            clock[3] += dt
        else:
            clock[3] = 0.0
        if clock[3] >= SETTLING_TIME_PER_LANE:
            clock[4] = 1.0
    if clock[4] == 1.0 and clock[1] < 0.0:
        # Stop exactly at each new stroke, including the full-width return.
        cycle = wp.floor(clock[2] / CYCLE_TIME)
        local = clock[2] - cycle * CYCLE_TIME
        lane = wp.min(int(local / (PASS_TIME + TURN_TIME)), LANES - 1)
        boundary = cycle * CYCLE_TIME + float(lane + 1) * (PASS_TIME + TURN_TIME)
        if lane == LANES - 1:
            boundary = (cycle + 1.0) * CYCLE_TIME
        next_time = clock[2] + dt
        if next_time >= boundary:
            clock[2] = boundary
            clock[3] = 0.0
            clock[4] = 0.0
        else:
            clock[2] = next_time
    clock[5] = load


@wp.kernel
def compensate_arm_sag(
    target: wp.array[wp.vec3], body_q: wp.array[wp.transform], wrist: int, correction: wp.array[float], dt: float
):
    desired = target[0]
    actual = wp.transform_point(body_q[wrist] * TOOL_FRAME, TOOL_OFFSET)
    n = surface_normal(desired[0], desired[1])
    # Slow integral height correction; never adds downward indentation.
    correction[0] = wp.clamp(correction[0] + 3.0 * dt * wp.dot(desired - actual, n), 0.0, 0.025)
    target[0] = desired + n * correction[0]


@wp.kernel
def reduce_force_graphic(
    pressure: wp.array[float],
    body_q: wp.array[wp.transform],
    wrist: int,
    strip_force: wp.array[float],
    footprint: wp.array[float],
):
    i = wp.tid()
    ix, iy = i // NY, i % NY
    x = X0 + float(ix) * (X1 - X0) / float(NX - 1)
    y = Y0 + float(iy) * (Y1 - Y0) / float(NY - 1)
    area = ((X1 - X0) / float(NX - 1)) * ((Y1 - Y0) / float(NY - 1)) / surface_normal(x, y)[2]
    local = wp.transform_point(wp.transform_inverse(body_q[wrist] * TOOL_FRAME), wp.vec3(x, y, surface_z(x, y)))
    strip = wp.clamp(int((local[1] / WIDTH + 0.5) * 12.0), 0, 11)
    wp.atomic_add(strip_force, strip, pressure[i] * area)
    # 8x8 maximum pooling preserves small contact patches in the side graphic.
    wp.atomic_max(footprint, (ix // 8) * 14 + iy // 8, pressure[i])


@wp.kernel
def move_hub(
    body_q: wp.array[wp.transform],
    wrist: int,
    rest: wp.array[wp.vec3],
    mass: wp.array[float],
    roll: wp.array[float],
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    dt: float,
):
    i = wp.tid()
    if mass[i] == 0.0:
        tf = body_q[wrist] * TOOL_FRAME
        spin = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), roll[0])
        p = wp.transform_point(tf, TOOL_OFFSET + wp.quat_rotate(spin, rest[i]))
        qd[i] = (p - q[i]) / dt
        q[i] = p


@wp.kernel
def roll_hub(
    body_q: wp.array[wp.transform],
    wrist: int,
    roll: wp.array[float],
    previous_center: wp.array[wp.vec3],
    previous_lean: wp.array[float],
):
    tf = body_q[wrist] * TOOL_FRAME
    p = wp.transform_point(tf, TOOL_OFFSET)
    tangent = wp.normalize(wp.vec3(1.0, 0.0, 0.14 - (p[0] - 0.54)))
    axis_x = wp.transform_vector(tf, wp.vec3(1.0, 0.0, 0.0))
    lean = wp.atan2(wp.dot(axis_x, surface_normal(p[0], p[1])), wp.dot(axis_x, tangent))
    roll[0] -= wp.dot(p - previous_center[0], tangent) / RADIUS + lean - previous_lean[0]
    previous_lean[0] = lean
    previous_center[0] = p


@wp.kernel
def read_contact_forces(
    count: wp.array[int],
    shapes: wp.array[int],
    normals: wp.array[wp.vec3],
    contact_f: wp.array[wp.spatial_vector],
    soft_offset: int,
    glass: int,
    forces: wp.array[float],
):
    c = wp.tid()
    forces[c] = 0.0
    if c < count[0] and shapes[c] == glass:
        # Soft rows follow the rigid CAPACITY, not the active rigid count.
        # Newton reports force on the shape (glass), opposite to the outward
        # normal. The first three wrench components are force; the rest torque.
        force_on_glass = wp.spatial_top(contact_f[soft_offset + c])
        forces[c] = wp.max(-wp.dot(force_on_glass, normals[c]), 0.0)


@wp.kernel
def distribute_pressure(
    count: wp.array[int], points: wp.array[wp.vec3], forces: wp.array[float], pressure: wp.array[float]
):
    c = wp.tid()
    if c >= count[0] or forces[c] <= 0.0:
        return
    p = points[c]
    dx = (X1 - X0) / float(NX - 1)
    dy = (Y1 - Y0) / float(NY - 1)
    cx = int(wp.round((p[0] - X0) / dx))
    cy = int(wp.round((p[1] - Y0) / dy))
    # A 12 mm footprint reconstructs pressure between the roller's surface
    # vertices. Normalize over the full stencil, including cells outside the
    # film: cropping at its boundary must not invent extra force.
    norm = 0.0
    for i in range(-5, 6):
        for j in range(-3, 4):
            rx = X0 + float(cx + i) * dx - p[0]
            ry = Y0 + float(cy + j) * dy - p[1]
            norm += wp.max(1.0 - (rx * rx + ry * ry) / 0.000144, 0.0)
    for i in range(-5, 6):
        for j in range(-3, 4):
            ix, iy = cx + i, cy + j
            if ix >= 0 and ix < NX and iy >= 0 and iy < NY:
                rx = X0 + float(ix) * dx - p[0]
                ry = Y0 + float(iy) * dy - p[1]
                w = wp.max(1.0 - (rx * rx + ry * ry) / 0.000144, 0.0)
                n = surface_normal(X0 + float(ix) * dx, Y0 + float(iy) * dy)
                cell_area = dx * dy / n[2]
                wp.atomic_add(pressure, ix * NY + iy, forces[c] * w / (norm * cell_area))


@wp.kernel
def initialize_bond_dose(required_dose: wp.array[float]):
    i = wp.tid()
    x = float(i // NY) / float(NX - 1)
    y = float(i % NY) / float(NY - 1)
    # Smooth, repeatable tougher patches; pressure alone determines bonding.
    patch_a = wp.exp(-((x - 0.65) ** 2.0 / 0.035 + (y - 0.6) ** 2.0 / 0.06))
    patch_b = wp.exp(-((x - 0.2) ** 2.0 / 0.025 + (y - 0.2) ** 2.0 / 0.04))
    required_dose[i] = 5000.0 + 35000.0 * wp.max(patch_a, patch_b)


@wp.kernel
def update_attachment(
    pressure: wp.array[float], attachment: wp.array[float], required_dose: wp.array[float], dt: float
):
    i = wp.tid()
    attachment[i] = wp.min(1.0, attachment[i] + wp.max(pressure[i] - 200.0, 0.0) * dt / required_dose[i])


@wp.kernel
def update_display(
    attachment: wp.array[float], pressure: wp.array[float], uvs: wp.array[wp.vec2], stats: wp.array[float]
):
    i = wp.tid()
    a = attachment[i]
    uvs[i] = wp.vec2(0.005 + 0.99 * a, 0.5)
    wp.atomic_add(stats, 0, a)
    if a >= 0.999:
        wp.atomic_add(stats, 1, 1.0)
    p = pressure[i]
    wp.atomic_max(stats, 2, p)
    x = X0 + float(i // NY) * (X1 - X0) / float(NX - 1)
    y = Y0 + float(i % NY) * (Y1 - Y0) / float(NY - 1)
    area = ((X1 - X0) / float(NX - 1)) * ((Y1 - Y0) / float(NY - 1)) / surface_normal(x, y)[2]
    wp.atomic_add(stats, 3, p * area)  # Integral of normal pressure over the laminate, in N.
    if p > 0.0:
        wp.atomic_add(stats, 4, area)


@wp.kernel
def tick(clock: wp.array[float], dt: float):
    clock[0] += dt


def grid_mesh(xs, ys, offset=0.0):
    """A crowned, doubly curved windshield patch, with upward triangle normals."""
    vertices = np.array(
        [(x, y, 0.32 + 0.14 * (x - 0.54) - 0.5 * (x - 0.54) ** 2 - 0.55 * y * y + offset) for x in xs for y in ys],
        dtype=np.float32,
    )
    faces = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            a = i * len(ys) + j
            faces.extend([a, a + len(ys), a + 1, a + 1, a + len(ys), a + len(ys) + 1])
    return vertices, np.array(faces, dtype=np.int32)


def roller_mesh():
    """Extrude a triangulated circular section into consistently split prisms."""
    section = [(0.0, 0.0)]
    for radius in (HUB_RADIUS, RADIUS):
        section.extend((radius * np.cos(a), radius * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False))
    section = np.asarray(section)
    triangles = Delaunay(section).simplices
    m = len(section)
    vertices = np.array([(x, y, z) for y in np.linspace(-WIDTH / 2, WIDTH / 2, 11) for x, z in section])
    tets = []
    for layer in range(10):
        for tri in triangles:
            a, b, c = np.sort(tri) + layer * m
            tets.extend([(a, b, c, c + m), (a, b, b + m, c + m), (a, a + m, b + m, c + m)])
    tets = np.array(tets)
    p = vertices[tets]
    inverted = np.linalg.det(np.stack((p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]), axis=-1)) < 0
    tets[inverted, :2] = tets[inverted, 1::-1]
    return vertices.astype(np.float32), tets.astype(np.int32)


class Example:
    def __init__(self, viewer, args):
        if args.roller_clearance not in (0.0, NO_CONTACT_CLEARANCE):
            raise ValueError("roller clearance must be 0 (bonding) or 0.10 m (no contact)")
        self.viewer = viewer
        self.sim_time = 0.0
        self.frame_dt = 1.0 / 60.0
        self.substeps = 6  # Even: graph replay preserves ping-pong buffer identities.
        self.sim_dt = self.frame_dt / self.substeps
        self.clearance = args.roller_clearance
        # Clock: time, completion time, path time, quiet duration, ready, previous load.
        # One small readback for the HUD; all simulation state remains on device.
        self.hud = wp.zeros(5 + 6 + 12 + 16 * 14, dtype=float)
        self.clock = self.hud[5:11]
        self.clock.assign(np.array([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
        self.motion = wp.zeros(1, dtype=float)
        self.display_phase = "Approaching slowly"
        self.stats = self.hud[:5]
        self.display_stats = np.zeros(5)
        self.force_history = deque(maxlen=180)
        self.last_display_time = -1.0
        self.last_hud_read = -1.0
        self.target_p = wp.zeros(1, dtype=wp.vec3)
        self.target_r = wp.zeros(1, dtype=wp.vec4)
        wp.launch(trajectory, 1, [self.clock, self.stats, self.clearance, self.target_p, self.target_r])

        asset = newton.utils.download_asset("universal_robots_ur5e", ref=ROBOT_ASSET_REVISION)
        builder = newton.ModelBuilder()
        builder.add_usd(
            str(asset / "usd_structured/ur5e.usda"),
            floating=False,
            collapse_fixed_joints=True,
            enable_self_collisions=False,
            force_position_velocity_actuation=True,
        )
        self.wrist = next(i for i, label in enumerate(builder.body_label) if label.endswith("wrist_3_link"))
        # Only the windshield collides with the soft rubber. Keep the holder
        # visual, rather than generating artificial rubber/axle self contacts.
        builder.shape_flags[:] = [
            int(f) & ~int(newton.ShapeFlags.COLLIDE_PARTICLES | newton.ShapeFlags.COLLIDE_SHAPES)
            for f in builder.shape_flags
        ]
        builder.joint_target_ke[:] = [6000.0] * 6
        builder.joint_target_kd[:] = [300.0] * 6
        builder.joint_q[:] = [3.14, -1.0, 1.5, -2.0, -1.57, 0.0]

        # Solve the starting pose before building the rubber, so it starts on
        # the wrist rather than being teleported after the first solver step.
        robot = builder.finalize()
        self.pos_obj = ik.IKObjectivePosition(self.wrist, wp.transform_point(TOOL_FRAME, TOOL_OFFSET), self.target_p)
        self.rot_obj = ik.IKObjectiveRotation(
            self.wrist, wp.transform_get_rotation(TOOL_FRAME), self.target_r, weight=0.5
        )
        self.ik_solver = ik.IKSolver(
            robot,
            n_problems=1,
            objectives=[
                self.pos_obj,
                self.rot_obj,
                ik.IKObjectiveJointLimit(robot.joint_limit_lower, robot.joint_limit_upper),
            ],
            lambda_initial=0.05,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.ik_q = wp.clone(robot.joint_q.reshape((1, robot.joint_coord_count)))
        self.ik_solver.step(self.ik_q, self.ik_q, iterations=100)
        builder.joint_q[:] = self.ik_q.numpy()[0].tolist()
        newton.eval_fk(robot, self.ik_q.flatten(), robot.joint_qd, robot)
        wrist_tf = wp.transform(*robot.body_q.numpy()[self.wrist]) * TOOL_FRAME
        self.initial_center = wp.transform_point(wrist_tf, TOOL_OFFSET)

        visual = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
        # Compact fork: a short wrist mount, a crossbar, and two axle supports
        # outside the rubber ends. The roller spins around the transverse axle.
        metal = (0.65, 0.68, 0.72)
        fork_y = WIDTH / 2 + 0.012
        builder.add_shape_box(
            self.wrist,
            xform=TOOL_FRAME * wp.transform((0, 0, 0.0175), wp.quat_identity()),
            hx=0.018,
            hy=0.018,
            hz=0.0175,
            cfg=visual,
            color=metal,
        )
        builder.add_shape_box(
            self.wrist,
            xform=TOOL_FRAME * wp.transform((0, 0, 0.035), wp.quat_identity()),
            hx=0.012,
            hy=fork_y + 0.006,
            hz=0.007,
            cfg=visual,
            color=metal,
        )
        for side in (-1, 1):
            builder.add_shape_box(
                self.wrist,
                xform=TOOL_FRAME * wp.transform((0, side * fork_y, 0.0675), wp.quat_identity()),
                hx=0.009,
                hy=0.006,
                hz=0.0325,
                cfg=visual,
                color=metal,
            )
        builder.add_shape_cylinder(
            self.wrist,
            xform=TOOL_FRAME * wp.transform(TOOL_OFFSET, wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2)),
            radius=HUB_RADIUS,
            half_height=fork_y + 0.008,
            cfg=visual,
            color=metal,
        )
        glass_v, glass_i = grid_mesh(np.linspace(X0, X1, 35), np.linspace(Y0, Y1, 41))
        # Close the collision mesh so inside/outside queries have an unambiguous sign.
        n = len(glass_v)
        bottom = glass_v.copy()
        bottom[:, 2] -= 0.008
        border = (
            [i * 41 for i in range(35)]
            + [34 * 41 + j for j in range(1, 41)]
            + [i * 41 + 40 for i in range(33, -1, -1)]
            + [j for j in range(39, 0, -1)]
        )
        sides = []
        for a, b in zip(border, border[1:] + border[:1], strict=True):
            sides.extend([b, a, a + n, b, a + n, b + n])
        glass_i = np.concatenate((glass_i, (glass_i.reshape(-1, 3)[:, ::-1] + n).flatten(), sides))
        glass_v = np.concatenate((glass_v, bottom))
        glass_cfg = newton.ModelBuilder.ShapeConfig(ke=1.0e6, kd=50.0, mu=0.4, margin=0.0, has_shape_collision=False)
        self.glass = builder.add_shape_mesh(
            -1, mesh=newton.Mesh(glass_v, glass_i), cfg=glass_cfg, color=(0.12, 0.24, 0.32), label="Windshield"
        )
        builder.add_shape_box(
            -1,
            xform=wp.transform((0.54, 0, 0.12), wp.quat_identity()),
            hx=0.17,
            hy=0.20,
            hz=0.12,
            cfg=visual,
            color=(0.12, 0.14, 0.17),
        )
        builder.add_ground_plane(cfg=visual)
        rest, tets = roller_mesh()
        world = np.array([wp.transform_point(wrist_tf, TOOL_OFFSET + wp.vec3(p)) for p in rest])
        builder.add_soft_mesh(
            pos=wp.vec3(),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(),
            vertices=world,
            indices=tets.flatten(),
            density=1000.0,
            k_mu=2.0e5,
            k_lambda=4.0e5,
            k_damp=0.02,
            particle_radius=0.002,
            color=(0.18, 0.35, 0.85),
            label="Tetrahedral rubber roller",
        )
        for i, p in enumerate(rest):
            if np.linalg.norm(p[[0, 2]]) < HUB_RADIUS + 1e-6:
                builder.particle_mass[i] = 0.0
                builder.particle_flags[i] = 0
        builder.color()
        self.model = builder.finalize()
        self.device = self.model.device
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.model)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        for state in (self.state_0, self.state_1):
            newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, state)
        self.control = self.model.control()
        # Static geometry cannot deform; high contact stiffness limits numerical overlap.
        self.model.soft_contact_ke = 1.0e6
        self.model.soft_contact_kd = 50.0
        self.height_correction = wp.zeros(1, dtype=float)
        self.strip_force = self.hud[11:23]
        self.footprint = self.hud[23:]
        self.display_strips = np.zeros(12)
        self.display_footprint = np.zeros((16, 14))
        self.rest = wp.array(rest, dtype=wp.vec3)
        self.roll = wp.zeros(1, dtype=float)
        self.previous_center = wp.array([self.initial_center], dtype=wp.vec3)
        self.previous_lean = wp.array([-np.pi / 3.0], dtype=float)
        # Only particle/glass contacts exist: at most one per roller vertex.
        self.collision = newton.CollisionPipeline(
            self.model, rigid_contact_max=0, soft_contact_max=self.model.particle_count, soft_contact_gap=0.01
        )
        self.contacts = self.collision.contacts()
        self.solver = SolverVBD(
            self.model,
            iterations=10,
            rigid_compliant_alm=True,
            rigid_joint_linear_ke=1e7,
            rigid_joint_angular_ke=1e7,
            particle_enable_self_contact=False,
        )
        # Allocate once before CUDA capture; every substep refreshes these GPU arrays.
        self.observables = self.solver.observables(kinds={self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)
        self.forces = wp.zeros(self.contacts.soft_contact_max, dtype=float)
        self.pressure = wp.zeros(NX * NY, dtype=float)
        self.attachment = wp.zeros(NX * NY, dtype=float)
        self.required_dose = wp.empty(NX * NY, dtype=float)
        wp.launch(initialize_bond_dose, NX * NY, [self.required_dose])
        film_v, film_i = grid_mesh(np.linspace(X0, X1, NX), np.linspace(Y0, Y1, NY), offset=0.0008)
        self.film_points = wp.array(film_v, dtype=wp.vec3)
        normals = np.column_stack((film_v[:, 0] - 0.68, 1.1 * film_v[:, 1], np.ones(len(film_v))))
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        self.film_normals = wp.array(normals, dtype=wp.vec3)
        self.film_indices = wp.array(film_i, dtype=int)
        self.film_xform = wp.array([wp.transform_identity()], dtype=wp.transform)
        self.film_color = wp.array([wp.vec3(1.0)], dtype=wp.vec3)
        self.film_material = wp.array([wp.vec4(0.7, 0.0, 0.0, 1.0)], dtype=wp.vec4)
        self.uvs = wp.zeros(NX * NY, dtype=wp.vec2)
        # Static color ramp; GPU UVs select each vertex's current attachment color.
        stops = np.array([[0.85, 0.07, 0.04], [1.0, 0.75, 0.05], [0.03, 0.8, 0.22]])
        self.texture = (
            255
            * np.array([np.interp(np.linspace(0, 1, 256), [0, 0.5, 1], stops[:, c]) for c in range(3)]).T[None, :, :]
        ).astype(np.uint8)
        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(1.6, -1.5, 1.4), pitch=-28.0, yaw=135.0)
        if hasattr(self.viewer, "register_ui_callback"):
            self.viewer.register_ui_callback(self.force_overlay, position="free")
        self.graph = None
        if self.device.is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        wp.launch(trajectory, 1, [self.clock, self.stats, self.clearance, self.target_p, self.target_r])
        wp.launch(
            compensate_arm_sag,
            1,
            [self.target_p, self.state_0.body_q, self.wrist, self.height_correction, self.frame_dt],
        )
        self.ik_solver.step(self.ik_q, self.ik_q, iterations=8)
        wp.copy(self.control.joint_target_q, self.ik_q.flatten())
        for _ in range(self.substeps):
            self.state_0.clear_forces()
            wp.launch(
                roll_hub, 1, [self.state_0.body_q, self.wrist, self.roll, self.previous_center, self.previous_lean]
            )
            wp.launch(
                move_hub,
                self.model.particle_count,
                [
                    self.state_0.body_q,
                    self.wrist,
                    self.rest,
                    self.model.particle_mass,
                    self.roll,
                    self.state_0.particle_q,
                    self.state_0.particle_qd,
                    self.sim_dt,
                ],
            )
            self.collision.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
                observables=self.observables,
            )
            c = self.contacts
            wp.launch(
                read_contact_forces,
                c.soft_contact_max,
                [
                    c.soft_contact_count,
                    c.soft_contact_shape,
                    c.soft_contact_normal,
                    self.observables.contact_f,
                    c.rigid_contact_max,
                    self.glass,
                    self.forces,
                ],
            )
            self.pressure.zero_()
            wp.launch(
                distribute_pressure,
                c.soft_contact_max,
                [c.soft_contact_count, c.soft_contact_body_pos, self.forces, self.pressure],
            )
            wp.launch(update_attachment, NX * NY, [self.pressure, self.attachment, self.required_dose, self.sim_dt])
            self.state_0, self.state_1 = self.state_1, self.state_0
            wp.launch(tick, 1, [self.clock, self.sim_dt])
        self.stats.zero_()
        wp.launch(update_display, NX * NY, [self.attachment, self.pressure, self.uvs, self.stats])
        self.strip_force.zero_()
        self.footprint.zero_()
        wp.launch(
            reduce_force_graphic,
            NX * NY,
            [self.pressure, self.state_0.body_q, self.wrist, self.strip_force, self.footprint],
        )
        self.motion.zero_()
        wp.launch(measure_motion, self.model.particle_count, [self.state_0.particle_qd, self.motion])
        wp.launch(advance_path, 1, [self.clock, self.stats, self.motion, self.clearance, self.frame_dt])

    def step(self):
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        # Read only HUD scalars and a small GPU-reduced graphic; the full field stays on GPU.
        now = time.perf_counter()
        if getattr(self.viewer, "gui", None) is not None and now - self.last_hud_read >= 0.05:
            hud = self.hud.numpy()
            self.last_hud_read = now
            self.display_stats = hud[:5]
            clock = hud[5:11]
            self.display_phase = (
                "Complete / retracting"
                if clock[1] >= 0
                else "Rolling"
                if clock[4]
                else "Approaching slowly"
                if clock[0] < APPROACH_TIME
                else "Waiting for roller to settle"
            )
            if self.display_phase == "Rolling":
                local = float(clock[2]) % CYCLE_TIME
                lane = min(int(local / (PASS_TIME + TURN_TIME)), LANES - 1)
                transfer = local - lane * (PASS_TIME + TURN_TIME) - PASS_TIME
                duration = RETURN_TIME if lane == LANES - 1 else TURN_TIME
                if transfer > 0:
                    self.display_phase = (
                        "Lifting roller"
                        if transfer < LIFT_TIME
                        else "Moving to next pass"
                        if transfer < duration - LOWER_TIME
                        else "Lowering roller"
                    )
            self.display_strips = hud[11:23]
            self.display_footprint = hud[23:].reshape(16, 14)
            if self.sim_time != self.last_display_time:
                self.force_history.append(float(self.display_stats[3]))
                self.last_display_time = self.sim_time
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_mesh(
            "Laminate attachment",
            self.film_points,
            self.film_indices,
            normals=self.film_normals,
            uvs=self.uvs,
            texture=self.texture,
            backface_culling=False,
            hidden=True,
            dynamic=True,
        )
        self.viewer.log_instances(
            "Bond field",
            "Laminate attachment",
            self.film_xform,
            scales=None,
            colors=self.film_color,
            materials=self.film_material,
        )
        self.viewer.end_frame()

    def gui(self, ui):
        stats = self.display_stats
        ui.text(self.display_phase)
        ui.text_wrapped("Windshield laminate | VBD tetrahedral roller")
        ui.text_wrapped("Red: loose    Yellow: bonding    Green: attached")
        ui.progress_bar(float(stats[1] / (NX * NY)), (-1, 0), f"{100 * stats[1] / (NX * NY):.1f}% bonded")
        ui.text(f"Peak contact pressure: {stats[2] / 1000:.1f} kPa")
        ui.text_wrapped("Overlapping passes repeat until every cell is bonded.")

    def force_graphic(self, ui):
        ui.separator()
        ui.text("Force across roller width")
        width = max(120.0, ui.get_content_region_avail().x - 4.0)
        origin = ui.get_cursor_screen_pos()
        draw = ui.get_window_draw_list()
        color = ui.color_convert_float4_to_u32
        vec = ui.ImVec2
        draw.add_rect_filled(
            vec(origin.x, origin.y + 3),
            vec(origin.x + width, origin.y + 20),
            color((0.18, 0.4, 0.95, 1.0)),
            rounding=7.0,
        )
        maximum = max(float(self.display_strips.max()), 1e-6)
        for i, force in enumerate(self.display_strips):
            if force <= 0.01:
                continue
            x = origin.x + (i + 0.5) * width / 12
            top, tip = origin.y + 24, origin.y + 31 + 55 * force / maximum
            shade = color((1.0, 0.8 - 0.6 * force / maximum, 0.1, 1.0))
            draw.add_line(vec(x, top), vec(x, tip - 5), shade, thickness=2.0)
            draw.add_triangle_filled(vec(x, tip), vec(x - 4, tip - 7), vec(x + 4, tip - 7), shade)
        ui.dummy((width, 92))
        ui.text(f"Peak strip: {self.display_strips.max():.1f} N")
        ui.text("Arrow lengths relative to peak")
        ui.text("Live pressure footprint")
        origin = ui.get_cursor_screen_pos()
        height = width * (X1 - X0) / (Y1 - Y0)
        for ix in range(16):
            for iy in range(14):
                t = float(np.clip(self.display_footprint[ix, iy] / 100000.0, 0.0, 1.0))
                rgb = (t, 0.08 + 0.65 * np.sin(np.pi * t), 0.18 + 0.65 * (1.0 - t) * min(t * 8, 1.0))
                x, y = origin.x + iy * width / 14, origin.y + (15 - ix) * height / 16
                draw.add_rect_filled(vec(x, y), vec(x + width / 14 + 0.5, y + height / 16 + 0.5), color((*rgb, 1.0)))
        ui.dummy((width, height))
        ui.text("0 (dark)       100+ kPa (red)")

    def force_overlay(self, ui):
        size = ui.get_io().display_size
        ui.set_next_window_pos((size.x - 16, size.y - 16), pivot=(1.0, 1.0))
        ui.set_next_window_bg_alpha(0.85)
        flags = (
            ui.WindowFlags_.no_decoration
            | ui.WindowFlags_.always_auto_resize
            | ui.WindowFlags_.no_saved_settings
            | ui.WindowFlags_.no_move
            | ui.WindowFlags_.no_focus_on_appearing
            | ui.WindowFlags_.no_nav
        )
        ui.begin("Roller contact forces", flags=flags)
        load, area = self.display_stats[3:5]
        ui.text("ROLLER / LAMINATE CONTACT")
        ui.text(f"Normal load: {load:7.1f} N")
        ui.text(f"Peak pressure: {self.display_stats[2] / 1000:6.1f} kPa")
        mean_pressure = load / area / 1000 if area > 0 else 0.0
        ui.text(f"Mean loaded pressure: {mean_pressure:6.1f} kPa")
        self.force_graphic(ui)
        if self.force_history:
            history = np.asarray(self.force_history, dtype=np.float32)
            ui.plot_lines(
                "##normal_load",
                history,
                graph_size=(260, 60),
                scale_min=0.0,
                scale_max=max(100.0, float(history.max()) * 1.1),
                overlay_text="Normal load (N)",
            )
        ui.end()

    def test_final(self):
        a = self.attachment.numpy()
        assert np.isfinite(self.state_0.particle_q.numpy()).all(), "Non-finite roller state"
        assert np.isfinite(self.state_0.body_q.numpy()).all(), "Non-finite robot state"
        assert np.all((a >= 0) & (a <= 1)), "Invalid adhesion field"
        newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)
        error = np.max(np.abs(self.state_0.joint_q.numpy() - self.ik_q.numpy()[0]))
        assert error < 0.10, f"Robot tracking error: {error:.3f} rad"
        assert int(self.contacts.soft_contact_count.numpy()[0]) <= self.contacts.soft_contact_max

        if self.clearance == NO_CONTACT_CLEARANCE:
            assert np.max(a) == 0, "Film bonded without roller contact"
            assert self.stats.numpy()[3] == 0, "Nonzero laminate load with lifted roller"
        elif self.sim_time >= 10.0:
            coverage = np.mean(a >= 0.999)
            assert coverage > MIN_TEN_SECOND_COVERAGE, f"Insufficient laminate coverage: {coverage:.2%}"
        print(
            f"Laminate test passed: {self.sim_time:.1f}s, bonded={np.mean(a >= 0.999):.2%}, "
            f"min={a.min():.3f}, mean={a.mean():.3f}, CUDA graph={self.graph is not None}"
        )

    @staticmethod
    def create_parser():
        parser = examples.create_parser()
        parser.add_argument(
            "--roller-clearance",
            type=parse_roller_clearance,
            default=0.0,
            help="Roller lift preset: 0 for bonding or 0.10 m for the no-contact check.",
        )
        return parser


def parse_roller_clearance(value: str) -> float:
    try:
        clearance = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("roller clearance must be 0 or 0.10 m") from exc
    if not math.isfinite(clearance) or clearance not in (0.0, NO_CONTACT_CLEARANCE):
        raise argparse.ArgumentTypeError("roller clearance must be 0 or 0.10 m")
    return clearance


if __name__ == "__main__":
    viewer, args = examples.init(Example.create_parser())
    example = Example(viewer, args)
    examples.run(example, args)
