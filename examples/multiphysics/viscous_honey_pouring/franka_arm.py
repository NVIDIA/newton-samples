# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render-only Franka FR3 articulation for the procedural scoop."""

import newton
import numpy as np
import warp as wp
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

ASSET_REF = "50157c6f6a19a179d7205586a6609da84f01665c"
GRIP = np.array([-0.073, 0.0, 0.025])  # raised handle center in scoop coordinates
# URDF finger origins are at hand z=0.0584; rubber pad centers another 0.04525 m out.
PAD_CENTER = np.array([0.0, 0.0, 0.10365])
# The original hand faces down when the scoop is level; both tilt about world Y.
HAND_IN_SCOOP = Rotation.from_euler("x", 180, degrees=True)

# Both source tracks of the published film: first the low pour, then the
# extended hold, turn and lateral withdrawal. Source ticks (1/60 s), then
# J1..J7 [deg]. J6 is unwrapped across 180 degrees.
POUR_KEYS = np.array(
    [
        [0, 0.04, 12.42, -0.06, -160.49, -0.07, 194.74, 45.04],
        [23, 0.04, 12.42, -0.06, -160.49, -0.07, 194.73, 45.04],
        [28, 0.04, 12.25, -0.06, -160.42, -0.07, 194.11, 45.04],
        [32, 0.04, 11.64, -0.06, -160.13, -0.08, 192.14, 45.04],
        [36, 0.0, 10.52, -0.04, -159.51, -0.09, 188.56, 45.05],
        [44, -0.06, 7.62, 0.06, -156.74, -0.07, 176.98, 45.03],
        [52, -0.07, 5.82, 0.09, -151.32, -0.02, 161.33, 44.99],
        [56, -0.06, 5.94, 0.08, -147.55, -0.01, 152.77, 44.99],
        [60, -0.04, 6.86, 0.08, -143.15, -0.01, 144.07, 44.98],
        [69, -0.04, 11.54, 0.06, -131.62, -0.01, 125.0, 44.98],
        [74, -0.04, 15.2, 0.06, -124.77, -0.02, 115.14, 44.99],
        [78, -0.06, 18.41, 0.05, -119.35, -0.02, 107.87, 44.99],
        [82, -0.06, 21.64, 0.05, -114.18, -0.02, 101.28, 44.99],
        [86, -0.06, 24.7, 0.05, -109.48, -0.02, 95.52, 44.99],
        [92, -0.07, 28.67, 0.05, -103.68, -0.02, 88.75, 45.0],
        [96, -0.07, 30.69, 0.06, -100.93, -0.02, 85.68, 45.0],
        [100, -0.07, 32.07, 0.06, -99.22, -0.02, 83.86, 45.0],
        [110, -0.06, 34.2, 0.07, -96.9, -0.01, 81.73, 45.02],
        [116, -0.04, 35.4, 0.08, -95.65, -0.01, 80.72, 45.03],
        [124, 0.0, 37.1, 0.09, -93.73, 0.0, 79.02, 45.05],
        [151, 0.04, 43.4, 0.12, -84.68, 0.06, 70.04, 45.13],
        [182, 0.1, 52.34, 0.16, -71.52, 0.16, 57.8, 45.26],
        [204, 0.14, 58.31, 0.19, -62.58, 0.23, 50.25, 45.36],
        [216, 0.16, 60.69, 0.2, -58.95, 0.26, 47.36, 45.4],
        [222, 0.16, 61.47, 0.2, -57.76, 0.27, 46.43, 45.41],
        [235, 0.17, 62.03, 0.21, -56.86, 0.28, 45.72, 45.42],
        [294, 0.17, 62.06, 0.21, -56.74, 0.28, 45.63, 45.42],
        [355, 0.17, 62.06, 0.21, -56.74, 0.28, 45.63, 45.42],
        [362, 0.17, 61.97, 0.21, -56.92, 0.28, 45.76, 45.42],
        [366, 0.17, 61.58, 0.2, -57.59, 0.28, 46.24, 45.42],
        [372, 0.16, 59.91, 0.2, -60.28, 0.27, 48.23, 45.41],
        [379, 0.16, 55.8, 0.19, -66.5, 0.25, 53.08, 45.38],
        [382, 0.16, 53.34, 0.19, -70.1, 0.24, 56.05, 45.37],
        [385, 0.16, 50.51, 0.19, -74.16, 0.23, 59.52, 45.36],
        [394, 0.18, 40.39, 0.2, -88.38, 0.23, 72.67, 45.36],
        [398, 0.21, 35.41, 0.22, -95.33, 0.25, 79.63, 45.39],
        [404, 0.29, 27.81, 0.27, -106.03, 0.29, 91.05, 45.48],
        [409, 0.39, 21.69, 0.36, -114.88, 0.35, 101.22, 45.62],
        [422, 0.94, 8.84, 0.8, -135.66, 0.48, 128.48, 46.42],
        [431, 1.61, 3.89, 1.3, -146.49, 0.26, 145.94, 47.67],
        [436, 2.08, 2.54, 1.6, -150.94, -0.25, 154.27, 48.85],
        [440, 2.48, 1.98, 1.81, -153.68, -1.06, 159.92, 50.18],
        [445, 3.0, 1.64, 1.95, -156.21, -2.76, 165.47, 52.46],
        [448, 3.31, 1.52, 1.97, -157.29, -4.15, 167.94, 54.14],
        [455, 3.99, 1.11, 1.91, -158.83, -7.85, 171.25, 58.44],
        [462, 4.56, 0.41, 2.15, -159.45, -10.51, 172.0, 61.96],
        [473, 5.47, -0.95, 3.16, -159.84, -12.36, 171.3, 65.65],
        [499, 7.49, -3.59, 5.74, -160.17, -13.25, 168.82, 70.91],
        [515, 8.29, -4.48, 6.7, -160.17, -13.22, 167.83, 72.57],
        [525, 8.56, -4.76, 7.0, -160.16, -13.19, 167.5, 73.09],
        [544, 8.69, -4.89, 7.12, -160.15, -13.18, 167.33, 73.36],
        [555, 8.68, -4.89, 7.12, -160.15, -13.18, 167.32, 73.37],
    ]
)


class FrankaArm:
    """Drive all seven joints and attach the scoop to the resulting hand transform.

    ``hand`` is the scene body index of ``fr3_hand``. In world coordinates,
    ``hand_pose(PAD_CENTER) == scoop_pose(GRIP)`` and the hand orientation is
    ``scoop_rotation * HAND_IN_SCOOP``.
    """

    begin, end = 2.0, 4.82  # metered emission interval [s]
    duration = POUR_KEYS[-1, 0] / 60

    def __init__(self, builder):
        asset = newton.utils.download_asset("franka_emika_panda", ref=ASSET_REF)
        with wp.ScopedDevice("cpu"):
            arm = newton.ModelBuilder(gravity=builder.gravity)
            arm.add_urdf(
                asset / "urdf/fr3_franka_hand.urdf",
                floating=False,
                enable_self_collisions=False,
            )
            self._hand = arm.body_label.index("fr3/fr3_hand")
            self._model = arm.finalize(device="cpu")
            self._state = self._model.state()
            self._trajectory = PchipInterpolator(POUR_KEYS[:, 0] / 60, np.deg2rad(POUR_KEYS[:, 1:]))
            self.pose(0.0)

        # Only publish visual meshes in the MPM scene. Link transforms come from
        # the private URDF articulation; there is no rigid-body solver to step.
        self._first_body = builder.body_count
        self.hand = self._first_body + self._hand
        for label, pose in zip(arm.body_label, self._state.body_q.numpy(), strict=True):
            builder.add_body(label=label, xform=wp.transform(pose[:3], pose[3:]), is_kinematic=True)
        self._end_body = builder.body_count
        visual = newton.ModelBuilder.ShapeConfig(has_particle_collision=False, has_shape_collision=False, density=0)
        for i, flags in enumerate(arm.shape_flags):
            if flags & newton.ShapeFlags.VISIBLE:
                builder.add_shape_mesh(
                    self._first_body + arm.shape_body[i],
                    mesh=arm.shape_source[i],
                    xform=arm.shape_transform[i],
                    scale=arm.shape_scale[i],
                    color=arm.shape_color[i],
                    cfg=visual,
                )

    def pose(self, t, state=None):
        """Return the scoop pose; optionally publish the same FK solution to the viewer."""
        angles = self._trajectory(np.clip(t, 0, self.duration))
        self._state.joint_q.assign(np.r_[angles, 0.012, 0.012].astype(np.float32))
        newton.eval_fk(self._model, self._state.joint_q, self._state.joint_qd, self._state)
        if state is not None:
            wp.copy(state.body_q[self._first_body : self._end_body], self._state.body_q)
        hand = self._state.body_q.numpy()[self._hand]
        hand_rot = Rotation.from_quat(hand[3:])
        scoop_rot = hand_rot * HAND_IN_SCOOP.inv()
        return hand[:3] + hand_rot.apply(PAD_CENTER) - scoop_rot.apply(GRIP), scoop_rot
