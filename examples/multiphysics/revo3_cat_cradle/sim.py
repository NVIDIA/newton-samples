# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 DavidLXu and contributors

"""Newton XPBD deformable loop with kinematic Revo3 collision proxies."""

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .contact_geometry import clear_initial_intersections, finger_capsule
from .motion import PickupMotion, RecordedMotion, TimeScaledMotion
from .rope import build_rope, site_positions, wrap_sites
from .rope_solver import RopeSolverXPBD
from .tension import adjust_lengths, tensioned_lengths


@dataclass
class Config:
    pickup_correction: bool = True
    command_seconds: float = 8.0
    fps: int = 30
    substeps: int = 96
    iterations: int = 32
    contact_relaxation: float = 0.35
    friction: float = 0.65
    radius: float = 0.001
    spacing: float = 0.003
    stretch_stiffness: float = 800.0
    stretch_damping: float = 0.01
    rope_linear_density: float = 0.004
    adaptive_length: bool = True
    adaptive_take_up_m: float = 0.01
    adaptive_tension_n: float = 0.08
    rope_length_m: float = 0.4417950868606567
    bend_stiffness: float = 0.002
    gravity: float = -9.81
    device: str = "cpu"

    def __post_init__(self):
        if not np.isfinite(self.adaptive_tension_n) or self.adaptive_tension_n < 0:
            raise ValueError("adaptive_tension_n must be finite and nonnegative")


class Simulation:
    def __init__(self, hand, config):
        self.config = config
        c = self.config
        if c.fps <= 0 or c.substeps <= 0 or c.iterations <= 0:
            raise ValueError("fps, substeps and iterations must be positive")
        if not np.isfinite(c.friction) or c.friction < 0:
            raise ValueError("friction must be finite and nonnegative")
        if not np.isfinite(c.rope_linear_density) or c.rope_linear_density <= 0:
            raise ValueError("rope_linear_density must be finite and positive")
        if not np.isfinite(c.stretch_stiffness) or c.stretch_stiffness <= 0:
            raise ValueError("stretch_stiffness must be finite and positive")
        if not np.isfinite(c.adaptive_take_up_m) or not 0 <= c.adaptive_take_up_m <= 0.05:
            raise ValueError("adaptive_take_up_m must be between 0 and 0.05 m")
        wp.init()
        self.hand = hand
        self.motion = RecordedMotion(self.hand)
        if c.pickup_correction:
            self.motion = PickupMotion(self.motion)
        self.motion = TimeScaledMotion(self.motion, self.motion.duration / c.command_seconds)
        self.t = 0.0
        self.q, self.phase = self.motion.sample(0)
        self.transforms = self.hand.fk(self.q)
        # These sites only construct the initial loop; they are never tracked.
        initial_sites = site_positions(self.transforms, wrap_sites(self.hand.side, c.radius))
        span_lengths = np.linalg.norm(np.roll(initial_sites, -1, axis=0) - initial_sites, axis=1)
        free_spans = np.arange(2, 15, 3)
        # Budget the sampled half-circle lengths, not their shorter chords;
        # otherwise moving the wraps rearward creates artificial free-span sag.
        wrap_length = sum(
            np.pi * (finger_capsule(finger, "DIP", self.hand.side)[2] + c.radius + 0.00015)
            for finger in ("thumb", "index", "middle", "ring", "little")
        )
        requested_length = c.rope_length_m
        if not np.isfinite(requested_length) or requested_length <= wrap_length:
            raise ValueError(f"rope length must exceed the initial wrap length ({wrap_length:.4f} m)")
        span_lengths[free_spans] *= (requested_length - wrap_length) / span_lengths[free_spans].sum()
        p, _, _ = build_rope(self.transforms, c.spacing, self.hand.side, span_lengths, c.radius)
        p = clear_initial_intersections(p, self.transforms, self.hand.side, c.radius)
        self.initial_positions = p.copy()
        self.rest_lengths = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        # Fixed mode keeps this material budget. Active mode initializes and
        # updates rest lengths from rope strain, with no hand-position target.
        self.rest_lengths *= requested_length / self.rest_lengths.sum()
        if c.adaptive_length:
            self.rest_lengths = tensioned_lengths(
                np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1),
                c.stretch_stiffness,
                force=c.adaptive_tension_n,
                take_up_m=c.adaptive_take_up_m,
            ).astype(np.float32)
        self.initial_rest_lengths = self.rest_lengths.copy()
        self.proxy_links = []
        b = newton.ModelBuilder(gravity=(0.0, 0.0, c.gravity))
        cfg = b.default_shape_cfg.copy()
        cfg.mu = c.friction
        # Proxies interact only with particles, never with each other.
        cfg.has_shape_collision = False
        for finger in ("thumb", "index", "middle", "ring", "little"):
            for segment in ("MCP", "PIP", "DIP"):
                name = f"{self.hand.side}_{finger}_{segment}_link"
                self.proxy_links.append(name)
                body = b.add_body(xform=self.as_warp(self.transforms[name]), is_kinematic=True, label=name)
                pos, _axis, radius, half_height = finger_capsule(finger, segment, self.hand.side)
                rot = (
                    wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), np.pi / 2)
                    if finger == "thumb"
                    else wp.quat_identity()
                )
                b.add_shape_capsule(
                    body,
                    xform=wp.transform(pos, rot),
                    radius=radius,
                    half_height=half_height,
                    cfg=cfg,
                    color=(0.64, 0.69, 0.74),
                )
        self.proxy_links.append(f"{self.hand.side}_hand_base_link")
        palm = b.add_body(xform=self.as_warp(self.transforms[self.proxy_links[-1]]), is_kinematic=True, label="palm")
        b.add_shape_box(
            palm,
            xform=wp.transform((0.0, 0.0, 0.058), wp.quat_identity()),
            hx=0.013,
            hy=0.039,
            hz=0.039,
            cfg=cfg,
            color=(0.25, 0.31, 0.38),
        )
        b.add_ground_plane(cfg=cfg)
        material_edges = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        masses = c.rope_linear_density * (material_edges + np.roll(material_edges, 1)) / 2
        for point, mass in zip(p, masses):
            b.add_particle(point, (0.0, 0.0, 0.0), mass=float(mass), radius=c.radius)
        n = len(p)
        for i in range(n):
            b.add_spring(i, (i + 1) % n, ke=c.stretch_stiffness, kd=c.stretch_damping, control=0.0)
            b.spring_rest_length[-1] = float(self.rest_lengths[i])
        # Weak two-hop springs resist kinking; this is a discrete elastic string,
        # not a torsion-bearing Cosserat rod or tetrahedral solid.
        for i in range(n):
            b.add_spring(i, (i + 2) % n, ke=c.bend_stiffness, kd=0.00001, control=0.0)
        self.model = b.finalize(device=c.device)
        self.spring_rest_buffer = self.model.spring_rest_length.numpy().copy()
        self.body_com_local = self.model.body_com.numpy().copy()
        self.model.soft_contact_mu = c.friction
        self.model.particle_adhesion = 0.0
        self.model.particle_cohesion = 0.0
        self.model.particle_mu = 0.25
        self.solver = RopeSolverXPBD(
            self.model, iterations=c.iterations, soft_body_relaxation=0.65, soft_contact_relaxation=c.contact_relaxation
        )
        self.contact_capacity = max(1024, 4 * n)
        self.pipeline = newton.CollisionPipeline(
            self.model, soft_contact_max=self.contact_capacity, rigid_contact_max=0
        )
        self.contacts = self.pipeline.contacts()
        self.state = self.model.state()
        self.next = self.model.state()
        self.control = self.model.control()
        self.contact_peak = 0

    @staticmethod
    def as_warp(t):
        return wp.transform(t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_quat())

    @staticmethod
    def body_kinematics(transforms, previous, local_com, dt):
        """Compute link poses and velocities at each collider's center of mass."""
        rotations = transforms[:, :3, :3]
        old_rotations = previous[:, :3, :3]
        com = np.einsum("nij,nj->ni", rotations, local_com) + transforms[:, :3, 3]
        old_com = np.einsum("nij,nj->ni", old_rotations, local_com) + previous[:, :3, 3]
        angular = Rotation.from_matrix(rotations @ old_rotations.transpose(0, 2, 1)).as_rotvec() / dt
        poses = np.column_stack((transforms[:, :3, 3], Rotation.from_matrix(rotations).as_quat()))
        velocities = np.column_stack(((com - old_com) / dt, angular))
        return poses, velocities

    def advance(self, end_time, move=True):
        c = self.config
        dt = 1 / (c.fps * c.substeps)
        for sub in range(c.substeps):
            t = end_time - (c.substeps - sub - 1) * dt if move else self.t
            self.q, self.phase = self.motion.sample(t)
            previous = self.transforms
            self.transforms = self.hand.fk(self.q)
            current = np.array([self.transforms[name] for name in self.proxy_links])
            old = np.array([previous[name] for name in self.proxy_links])
            poses, velocities = self.body_kinematics(current, old, self.body_com_local[: len(self.proxy_links)], dt)
            self.state.body_q.assign(np.asarray(poses, dtype=np.float32))
            self.state.body_qd.assign(np.asarray(velocities, dtype=np.float32))
            self.state.clear_forces()
            if c.adaptive_length:
                self.update_rest_lengths(dt)
            self.pipeline.collide(self.state, self.contacts)
            count = int(self.contacts.soft_contact_count.numpy()[0])
            if count > self.contact_capacity:
                raise RuntimeError("Soft contact buffer overflow; increase contact_capacity")
            self.contact_peak = max(self.contact_peak, count)
            self.solver.step(self.state, self.next, self.control, self.contacts, dt)
            self.state, self.next = self.next, self.state
        self.t = end_time if move else self.t
        self.contact_peak = max(self.contact_peak, int(self.contacts.soft_contact_count.numpy()[0]))

    def update_rest_lengths(self, dt):
        c = self.config
        self.rest_lengths = adjust_lengths(
            self.state.particle_q.numpy(),
            self.rest_lengths,
            self.initial_rest_lengths,
            c.stretch_stiffness,
            dt,
            c.adaptive_take_up_m,
            force=c.adaptive_tension_n,
        )
        self.spring_rest_buffer[: self.model.particle_count] = self.rest_lengths
        self.model.spring_rest_length.assign(self.spring_rest_buffer)
