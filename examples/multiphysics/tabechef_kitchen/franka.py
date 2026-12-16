# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Franka OpenBox: probe, change grasp patch, then open the passive lid."""

import newton
import newton.viewer
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo

from .arm_motion import CONTROL_HZ, FPS, FRAMES, OPEN_GOAL, PINCH_END, PROBE_END, TRANSFER_END, joint_references
from .franka_scene import ASSET_REF, add_arm, add_box, add_kitchen
from .simulation import OpenBoxSimulation

SUBSTEPS = 4
PROBE_TICK, TRANSFER_TICK, PINCH_TICK = [round(t * CONTROL_HZ) for t in (PROBE_END, TRANSFER_END, PINCH_END)]


@wp.kernel
def _drive(tick: wp.array[int], refs: wp.array2d[float], targets: wp.array[float]):
    i = wp.tid()
    targets[i] = refs[wp.min(tick[0], refs.shape[0] - 1), i]


@wp.kernel
def _measure(
    count: wp.array[int],
    a: wp.array[int],
    b: wp.array[int],
    p0: wp.array[wp.vec3],
    p1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    force: wp.array[wp.spatial_vector],
    owner: wp.array[int],
    lid: int,
    left: int,
    right: int,
    q: wp.array[float],
    hinge: int,
    tick: wp.array[int],
    stats: wp.array[float],
):
    lf, rf, probe = wp.float32(0), wp.float32(0), wp.float32(0)
    pinch_left, pinch_right = wp.float32(0), wp.float32(0)
    for i in range(wp.min(count[0], a.shape[0])):
        sa, sb = a[i], b[i]
        if sa < 0 or sb < 0:
            continue
        ba, bb = owner[sa], owner[sb]
        finger = wp.int32(-1)
        x = wp.float32(0)
        if ba == lid:
            finger = bb
            x = p0[i][0]
        elif bb == lid:
            finger = ba
            x = p1[i][0]
        if finger == left or finger == right:
            f = wp.abs(wp.dot(wp.spatial_top(force[i]), normal[i]))
            if finger == left:
                lf += f
            else:
                rf += f
            if x < -0.018:
                probe += f
            if x > 0.018:
                if finger == left:
                    pinch_left += f
                else:
                    pinch_right += f
    opening = wp.degrees(q[hinge])
    stats[0] = opening
    stats[1] = lf
    stats[2] = rf
    tick[1] += 1
    now = float(tick[1]) / float(CONTROL_HZ)
    if stats[3] == 0.0 and opening >= 6.5 and probe > 0.02:
        stats[3] = now
    if stats[3] > 0.0 and stats[4] == 0.0 and lf + rf < 0.01:
        stats[4] = now
    if stats[4] > 0.0 and stats[5] == 0.0 and pinch_left > 0.02 and pinch_right > 0.02:
        stats[5] = now
    # Stop advancing the *arm reference* at a phase boundary until physics confirms success.
    i = tick[0]
    if not (
        (i == PROBE_TICK and stats[3] == 0.0)
        or (i == TRANSFER_TICK and stats[4] == 0.0)
        or (i == PINCH_TICK and stats[5] == 0.0)
    ):
        tick[0] += 1


class FrankaOpenBox(OpenBoxSimulation):
    def __init__(self, viewer, device=None):
        super().__init__(
            viewer, device, ticks_per_frame=CONTROL_HZ // FPS, control_dt=1 / CONTROL_HZ, substeps=SUBSTEPS
        )
        with wp.ScopedDevice(self.device):
            b = newton.ModelBuilder()
            SolverMuJoCo.register_custom_attributes(b)
            urdf = newton.utils.download_asset("franka_emika_panda", ref=ASSET_REF) / "urdf/fr3_franka_hand.urdf"
            self.left, self.right = add_arm(b, urdf)
            refs = joint_references(urdf)
            b.joint_q[:9] = refs[0].tolist()
            b.joint_target_q[:9] = refs[0].tolist()
            self.lid, hinge = add_box(b)
            self.hinge = b.joint_q_start[hinge]
            add_kitchen(b)
            self.model = b.finalize()
            self.state, self.next_state = self.model.state(), self.model.state()
            self.control = self.model.control()
            newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
            self.solver = SolverMuJoCo(
                self.model,
                use_mujoco_cpu=self.device.is_cpu,
                use_mujoco_contacts=True,
                integrator="implicitfast",
                nconmax=128,
                njmax=512,
            )
            self.contacts = newton.Contacts(128, 0, device=self.device)
            self.observables = self.solver.observables({self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)
            self.refs = wp.array(refs, dtype=float)
            # Reference tick (can wait at contact gates) and elapsed physics ticks.
            self.tick = wp.zeros(2, dtype=int)
            self.stats = wp.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        viewer.set_model(self.model)
        viewer.set_camera(pos=wp.vec3(1.18, -1.13, 0.74), pitch=-20, yaw=128)
        self._capture_frame()

    def _set_target(self):
        wp.launch(_drive, 9, inputs=[self.tick, self.refs, self.control.joint_target_q], device=self.device)

    def _observe(self):
        c = self.contacts
        wp.launch(
            _measure,
            1,
            inputs=[
                c.rigid_contact_count,
                c.rigid_contact_shape0,
                c.rigid_contact_shape1,
                c.rigid_contact_point0,
                c.rigid_contact_point1,
                c.rigid_contact_normal,
                self.observables.contact_f,
                self.model.shape_body,
                self.lid,
                self.left,
                self.right,
                self.state.joint_q,
                self.hinge,
                self.tick,
                self.stats,
            ],
            device=self.device,
        )

    def render(self):
        self.viewer.begin_frame(self.frame / FPS)
        self.viewer.log_state(self.state)
        if not isinstance(self.viewer, newton.viewer.ViewerNull):
            angle, left, right, *_ = self.stats.numpy()
            self.viewer.log_scalar("Lid opening [deg]", float(angle))
            self.viewer.log_scalar("Gripper-lid normal force [N]", float(left + right))
        self.viewer.end_frame()

    def test_final(self):
        metrics = self.stats.numpy()
        angle, left, right, handoff, released, regrasped = metrics
        print(
            f"Franka OpenBox: {angle:.2f} deg, pad loads {left:.2f}/{right:.2f} N, "
            f"handoff {handoff:.2f} s, release {released:.2f} s, regrasp {regrasped:.2f} s"
        )
        if (
            self.frame < FRAMES
            or not np.isfinite(metrics).all()
            or not np.isfinite(self.state.body_q.numpy()).all()
            or not 0 < handoff < released < regrasped
            or not OPEN_GOAL <= angle < 133
            or min(left, right) <= 0.02
        ):
            raise AssertionError(
                "Expected finger contact, release, a two-finger regrasp on the second patch, and a fully open lid"
            )
