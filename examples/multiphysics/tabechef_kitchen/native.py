# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TabeChef OpenBox: establish the first contact and lift the passive lid to handoff.

A three-axis position servo moves the probe; there is no lid target or attachment.
"""

from pathlib import Path

import newton
import newton.viewer
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo

from .procedural import build_procedural
from .simulation import OpenBoxSimulation, set_hinge_friction

NUM_FRAMES = 120
FPS = 60
HANDOFF_DEG = 6.5  # TaskCfg.handoff_open_deg, measured from the closed stop
CONTROL_DT = 1 / 120
SUBSTEPS = 8  # NewtonEnvironmentCfg.substeps per control tick
APPROACH_END = 0.6
TURN_END = 0.9


@wp.kernel
def _command(
    tick: wp.array[int],
    metrics: wp.array[float],
    goals: wp.array[wp.vec3],
    start: wp.vec3,
    hinge_yz: wp.vec2,
    initial: float,
    drive: int,
    targets: wp.array[float],
):
    if metrics[2] != 0.0:
        return  # A loaded handoff freezes the probe, never the lid.
    i = tick[0]
    goal = goals[wp.min(i, goals.shape[0] - 1)]
    if float(i) * CONTROL_DT < TURN_END:  # Track the moving lid through the turn.
        metrics[3] = wp.radians(initial - metrics[0])
    roll = metrics[3]
    y, z = goal[0] - hinge_yz[0], goal[1] - hinge_yz[1]
    c, s = wp.cos(roll), wp.sin(roll)
    yz = hinge_yz + wp.vec2(c * y - s * z, s * y + c * z) - wp.vec2(start[0], start[1])
    if float(i) * CONTROL_DT >= APPROACH_END:  # Limit the loaded servo to 25 mm/s.
        previous = wp.vec2(targets[drive], targets[drive + 1])
        delta = yz - previous
        yz = previous + delta * wp.min(1.0, 0.025 * CONTROL_DT / wp.max(wp.length(delta), 1.0e-12))
    targets[drive] = yz[0]
    targets[drive + 1] = yz[1]
    targets[drive + 2] = goal[2] + roll - start[2]


@wp.kernel
def _observe(
    n: wp.array[int],
    a: wp.array[int],
    b: wp.array[int],
    bodies: wp.array[int],
    finger: int,
    lid: int,
    normals: wp.array[wp.vec3],
    forces: wp.array[wp.spatial_vector],
    q: wp.array[float],
    hinge: int,
    closed: float,
    tick: wp.array[int],
    metrics: wp.array[float],
):
    load = wp.float32(0.0)
    for i in range(wp.min(n[0], a.shape[0])):
        sa, sb = a[i], b[i]
        if (sa == finger and sb >= 0 and bodies[sb] == lid) or (sb == finger and sa >= 0 and bodies[sa] == lid):
            load += wp.abs(wp.dot(wp.spatial_top(forces[i]), normals[i]))
    tick[0] += 1
    metrics[0] = wp.degrees(q[hinge]) - closed
    metrics[1] = load
    if metrics[2] == 0.0 and metrics[0] >= HANDOFF_DEG and metrics[1] > 0.01:
        metrics[2] = float(tick[0]) * CONTROL_DT


class Native(OpenBoxSimulation):
    def __init__(self, viewer, source: Path | None = None, device=None):
        super().__init__(viewer, device, ticks_per_frame=2, control_dt=CONTROL_DT, substeps=SUBSTEPS)
        self._metrics_frame = -1
        with wp.ScopedDevice(self.device):
            b = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(b)
            b.default_shape_cfg.gap = 1e-4
            if source is None:
                scene = build_procedural(b)
            else:
                from .original import build_original

                scene = build_original(b, source)
            self.lid, self.finger_shape = scene.lid, scene.collider
            self.closed_deg, self.initial_open_deg = scene.closed_deg, scene.initial_open_deg
            self.hinge_q = b.joint_q_start[scene.hinge]
            self.hinge_dof = b.joint_qd_start[scene.hinge]
            set_hinge_friction(b, scene.hinge)
            poses = scene.poses
            start = poses[0]
            times = np.array([0, APPROACH_END, TURN_END, 1.25, 1.8])
            ticks = np.arange(1, round(times[-1] / CONTROL_DT) + 1) * CONTROL_DT
            i = np.clip(np.searchsorted(times, ticks) - 1, 0, len(times) - 2)
            f = ((ticks - times[i]) / (times[i + 1] - times[i]))[:, None]
            self.goals = wp.array(poses[i, 1:] + f * f * (3 - 2 * f) * (poses[i + 1, 1:] - poses[i, 1:]), dtype=wp.vec3)
            self.start = wp.vec3(*start[1:])
            self.hinge_yz = wp.vec2(*scene.hinge_yz)
            dof = b.JointDofConfig
            drive = b.add_joint_d6(
                -1,
                scene.probe,
                parent_xform=wp.transform(start[:3], wp.quat_identity()),
                child_xform=wp.transform((0, 0, 0), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), float(-start[3]))),
                linear_axes=[dof(axis=axis, target_ke=3000, target_kd=25) for axis in (newton.Axis.Y, newton.Axis.Z)],
                angular_axes=[dof(axis=newton.Axis.X, target_ke=5, target_kd=0.08)],
                label="CartesianProbe",
            )
            b.add_articulation([drive], label="Probe")
            b.add_ground_plane(label="WorkSurface", cfg=b.ShapeConfig(is_visible=False))
            self.model = b.finalize()
            self.drive_start = int(self.model.joint_target_q_start.numpy()[drive])
            # Both asset property files request Newton force-space contact
            # gains (mujoco:solref_mode=0). Native MuJoCo collision does not
            # do that conversion; use Newton's collision pipeline on *both*
            # devices, as in TabeChef's NewtonEnvironmentCfg.
            self.model.mujoco.solref_mode.fill_(0)
            self.state = self.model.state()
            self.next_state = self.model.state()
            self.control = self.model.control()
            self.tick = wp.zeros(1, dtype=int)
            # Opening (deg), normal load (N), first loaded handoff (s), tracking correction (rad).
            self.metrics = wp.array([self.initial_open_deg, 0, 0, 0], dtype=float)
            newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
            self.pipeline = newton.CollisionPipeline(self.model, rigid_contact_max=128)
            self.contacts = self.pipeline.contacts()
            self.solver = SolverMuJoCo(
                self.model, use_mujoco_contacts=False, integrator="implicitfast", nconmax=128, njmax=512
            )
            self.observables = self.solver.observables({self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)
        self.viewer.set_model(self.model)
        if isinstance(self.viewer, newton.viewer.ViewerGL):
            if source is None:
                self.viewer.set_camera(pos=wp.vec3(0.80, -0.285, 0.19), pitch=-14, yaw=137.5)
            else:
                self.viewer.set_camera(pos=wp.vec3(0.78, -0.46, 0.29), pitch=-18.0, yaw=121.0)
        self._capture_frame()

    def _observe(self):
        c = self.contacts
        wp.launch(
            _observe,
            1,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                self.model.shape_body,
                self.finger_shape,
                self.lid,
                c.rigid_contact_normal,
                self.observables.contact_f,
                self.state.joint_q,
                self.hinge_q,
                self.closed_deg,
                self.tick,
                self.metrics,
            ],
            device=self.device,
        )

    def _set_target(self):
        wp.launch(
            _command,
            1,
            inputs=[
                self.tick,
                self.metrics,
                self.goals,
                self.start,
                self.hinge_yz,
                self.initial_open_deg,
                self.drive_start,
                self.control.joint_target_q,
            ],
            device=self.device,
        )

    @property
    def sim_time(self):
        return self.frame / FPS

    def _read_metrics(self):
        if self._metrics_frame != self.frame:
            self._host_metrics = self.metrics.numpy()
            self._metrics_frame = self.frame
        return self._host_metrics

    @property
    def handoff_time(self):
        return float(self._read_metrics()[2]) or None

    def opening_deg(self):
        return float(self._read_metrics()[0])

    def lid_contact_force(self):
        """Compressive force [N] from *only* the finger/lid contact rows."""
        return float(self._read_metrics()[1])

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        if not isinstance(self.viewer, newton.viewer.ViewerNull):
            self.viewer.log_scalar("Passive lid opening [deg]", self.opening_deg())
            self.viewer.log_scalar("Probe-lid normal force [N]", self.lid_contact_force())
        self.viewer.end_frame()

    def validate(self):
        if self.frame < NUM_FRAMES:
            raise AssertionError(f"Run at least {NUM_FRAMES} frames to validate the loaded handoff and hold")
        angle = self.opening_deg()
        if (
            self.handoff_time is None
            or not np.isfinite(self.state.body_q.numpy()).all()
            or not HANDOFF_DEG <= angle <= 12
        ):
            raise AssertionError(f"Passive lid did not reach a stable handoff: opening={angle:.3f} deg")
        if not self.lid_contact_force() > 0.01:
            raise AssertionError("The held probe is not supporting the lid")

    def test_final(self):
        self.validate()
        print(f"OpenBox handoff: lid {self.opening_deg():.2f} deg, probe/lid force {self.lid_contact_force():.2f} N")
