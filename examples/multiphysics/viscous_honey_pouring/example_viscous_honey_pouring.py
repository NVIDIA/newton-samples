# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Franka arm tilts a scoop to deposit viscous honey on a plate."""

import argparse
import math

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM

import examples
from examples.multiphysics.viscous_honey_pouring.franka_arm import FrankaArm
from examples.multiphysics.viscous_honey_pouring.presentation import FPS, FRAMES, ShotCamera, source_time
from examples.multiphysics.viscous_honey_pouring.spoon_fill import ScoopFill

DT = 1 / 120
SPACING = 0.0025
EXIT_SPEED = 0.15
PLATE_X = 0.542
PLATE_RADIUS = 0.07
PLATE_TOP = 0.012
LIP = np.array([0.042, 0, 0.005])
HONEY_COLOR = (0.94, 0.48, 0.055)


def _parse_viscosity(value: str) -> float:
    try:
        viscosity = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("viscosity must be finite and positive") from exc
    if not math.isfinite(viscosity) or viscosity <= 0:
        raise argparse.ArgumentTypeError("viscosity must be finite and positive")
    return viscosity


def deposition_counts(points):
    """Partition issued particles into deposited, spilled, and above the measurement band."""
    if not np.isfinite(points).all():
        raise ValueError("Non-finite honey particle position")
    near_plate = points[:, 2] <= PLATE_TOP + 2 * SPACING
    on_disk = np.hypot(points[:, 0] - PLATE_X, points[:, 1]) <= PLATE_RADIUS
    deposited = near_plate & on_disk & (points[:, 2] >= PLATE_TOP - SPACING)
    return int(deposited.sum()), int((near_plate & ~deposited).sum()), int((~near_plate).sum())


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        self.arm = FrankaArm(builder)

        # One layer every two substeps: layer spacing equals discharge speed times interval.
        self.packet_steps = round(SPACING / (EXIT_SPEED * DT))
        self.first_step = math.ceil(self.arm.begin / DT)
        self.end_step = math.ceil(self.arm.end / DT)
        axis = np.arange(-2, 3) * SPACING
        self.layer = LIP + np.array([[0, y, z] for y in axis for z in axis if np.hypot(y, z) <= 2 * SPACING])
        layers = len(range(self.first_step, self.end_step, self.packet_steps))
        self.capacity = layers * len(self.layer)
        self.emitted = self.tick = 0
        self.frame = -1

        center, rotation = self.arm.pose(0)
        self.cup = builder.add_body(xform=wp.transform(center, rotation.as_quat()), is_kinematic=True, label="scoop")
        # A shallow open scoop, visualizing the prescribed boundary upstream of the lip.
        visual = newton.ModelBuilder.ShapeConfig(has_particle_collision=False, has_shape_collision=False)
        scoop_boxes = [
            ((-0.073, 0, 0.025), (0.035, 0.012, 0.004)),  # raised handle between the fingers
            ((0, 0, 0), (0.04, 0.018, 0.002)),
            ((-0.038, 0, 0.01), (0.002, 0.018, 0.012)),
            ((0, -0.018, 0.008), (0.04, 0.002, 0.01)),
            ((0, 0.018, 0.008), (0.04, 0.002, 0.01)),
        ]
        for offset, half_sizes in scoop_boxes:
            builder.add_shape_box(
                self.cup,
                xform=wp.transform(offset, wp.quat_identity()),
                hx=half_sizes[0],
                hy=half_sizes[1],
                hz=half_sizes[2],
                cfg=visual,
                color=(0.30, 0.48, 0.56),
            )
        builder.add_shape_cylinder(
            -1,
            xform=wp.transform((PLATE_X, 0, PLATE_TOP / 2), wp.quat_identity()),
            radius=PLATE_RADIUS,
            half_height=PLATE_TOP / 2,
            color=(0.83, 0.86, 0.89),
        )
        builder.add_ground_plane()
        builder.add_particles(
            pos=[tuple(center)] * self.capacity,
            vel=[(0, 0, 0)] * self.capacity,
            mass=[1400 * SPACING**3] * self.capacity,
            radius=[SPACING / 2] * self.capacity,
            flags=[0] * self.capacity,
        )
        self.model = builder.finalize()
        self.model.mpm.viscosity.fill_(args.viscosity)
        self.model.mpm.friction.zero_()
        self.model.mpm.yield_pressure.fill_(1e4)
        self.model.mpm.tensile_yield_ratio.fill_(0.0025)
        device = self.model.device
        self.use_cuda_graph = device.is_cuda and wp.is_mempool_enabled(device) and wp.is_conditional_graph_supported()
        self.graph = None
        # Particle contacts keep thin liquid on the ground after it spills off the plate.
        self.config = SolverImplicitMPM.Config(
            grid_type="sparse", voxel_size=2 * SPACING, max_iterations=48, collider_basis="pic27"
        )
        if self.use_cuda_graph:
            # The full 0.001 Pa·s pour peaked at 604 active cells, 24 leaves and 3 lower nodes.
            # Reserve headroom for the spread rather than one cell and leaf per emitted particle.
            self.config.max_active_cell_count = 1024
            self.config.max_leaf_node_count = 64
            self.config.max_lower_node_count = 8
        self.solver = None
        self.state = self.model.state()
        self.fill = ScoopFill(device)
        self.colors = wp.full(self.capacity, wp.vec3(*HONEY_COLOR), dtype=wp.vec3, device=device)
        viewer.set_model(self.model)
        viewer.show_particles = False
        self.camera = ShotCamera() if isinstance(viewer, newton.viewer.ViewerGL) else None
        if self.camera:
            self.camera.update(viewer, 0)

    @property
    def sim_time(self):
        return source_time(self.frame)

    def step(self):
        self.frame += 1
        # Advance only the physics ticks crossed by this presentation frame.
        # An initial hold or slow-motion frame may not need a solver step.
        target_tick = math.floor(self.sim_time / DT + 1e-9)
        while self.tick < target_tick:
            if self.first_step <= self.tick < self.end_step and (self.tick - self.first_step) % self.packet_steps == 0:
                t = self.tick * DT
                center, rotation = self.arm.pose(t)
                previous, previous_rotation = self.arm.pose(t - DT)
                positions = center + rotation.apply(self.layer)
                velocities = (positions - (previous + previous_rotation.apply(self.layer))) / DT
                velocities += rotation.apply([EXIT_SPEED, 0, 0])
                rows = slice(self.emitted, self.emitted + len(self.layer))
                self.state.particle_q[rows].assign(positions.astype(np.float32))
                self.state.particle_qd[rows].assign(velocities.astype(np.float32))
                self.model.particle_flags[rows].fill_(int(newton.ParticleFlags.ACTIVE))
                if self.solver is None:
                    self.model.particle_q[rows].assign(self.state.particle_q[rows])
                    self.solver = SolverImplicitMPM(self.model, config=self.config)
                else:
                    self.solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
                self.emitted += len(self.layer)
            if self.graph is not None:
                wp.capture_launch(self.graph)
            elif self.solver is not None:
                self.solver.step(self.state, self.state, None, None, DT)
                if self.use_cuda_graph:
                    # The first live step warms the solver. Capture in place for all subsequent substeps.
                    with wp.ScopedCapture(device=self.model.device) as capture:
                        self.solver.step(self.state, self.state, None, None, DT)
                    self.graph = capture.graph
            self.tick += 1

    def render(self):
        t = self.sim_time
        # The arm and scoop are visual; the fluid interacts only with the plate and ground.
        cup = self.arm.pose(t, self.state)
        self.state.body_q[self.cup : self.cup + 1].assign(np.asarray([[*cup[0], *cup[1].as_quat()]], dtype=np.float32))
        frame = max(self.frame, 0)
        if self.camera:
            self.camera.update(self.viewer, frame)
        self.viewer.begin_frame(frame / FPS)
        self.viewer.log_state(self.state)
        remaining = (self.capacity - self.emitted) / self.capacity
        self.fill.render(self.viewer, *cup, remaining, min(t / self.arm.begin, 1.0), HONEY_COLOR)
        # An empty slice before the first emission prevents USD from back-filling frame zero.
        self.viewer.log_points(
            "/honey",
            self.state.particle_q[: self.emitted],
            radii=SPACING * 0.7,
            colors=self.colors[: self.emitted],
            hidden=not self.emitted,
        )
        self.viewer.end_frame()

    def counts(self):
        if self.solver is not None:
            self.solver.check_sparse_grid_rebuild_status()
        return deposition_counts(self.state.particle_q.numpy()[: self.emitted])

    def test_final(self):
        deposited, spilled, above_band = self.counts()
        print(f"Honey particles: {deposited} deposited, {spilled} spilled, {above_band} above the measurement band")
        if self.emitted != self.capacity or deposited == 0:
            raise ValueError("Run through the full discharge and allow the honey to reach the plate")

    @staticmethod
    def create_parser():
        parser = examples.create_parser()
        parser.set_defaults(num_frames=FRAMES)
        parser.add_argument("--viscosity", type=_parse_viscosity, default=12.0, help="Dynamic viscosity in Pa s")
        return parser


if __name__ == "__main__":
    viewer, args = examples.init(Example.create_parser())
    if args.viewer == "gl" and not args.headless and args.render_fps is None:
        args.render_fps = FPS
    examples.run(Example(viewer, args), args)
