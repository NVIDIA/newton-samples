# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Timing and framing of the published 20-second honey shot."""

import numpy as np
import warp as wp
from scipy.interpolate import PchipInterpolator

FPS = 24
FRAMES = 480
# Presentation seconds -> physical seconds. The MPM timestep itself never changes.
_CLOCK = PchipInterpolator([0, 1.10, 8.21, 9.74, 10.52, 15.90, 20], [0, 0, 4.92, 5.28, 5.92, 9.03, 9.25])


def source_time(frame):
    return float(_CLOCK(np.clip(frame / FPS, 0, 20)))


class ShotCamera:
    """Follow the reference dolly until the user navigates the GL camera."""

    def __init__(self):
        self.last_pose = None
        self.follow = True

    @staticmethod
    def _pose(camera):
        return np.array([*camera.pos, camera.pitch, camera.yaw, camera.fov])

    def update(self, viewer, frame):
        camera = viewer.camera
        if self.last_pose is not None and not np.allclose(self._pose(camera), self.last_pose, atol=1e-5):
            self.follow = False
        if not self.follow:
            return
        u = np.clip(frame / (FRAMES - 1), 0, 1)
        w = u * u * (3 - 2 * u)
        eye = (1 - w) * np.array([1.02, -0.454, 0.345]) + w * np.array([0.91, -0.408, 0.315])
        target = (1 - w) * np.array([0.520, 0.015, 0.097]) + w * np.array([0.518, 0.022, 0.069])
        viewer.set_camera(pos=wp.vec3(*eye))
        camera.look_at(wp.vec3(*target))
        # Match the horizontal 36 mm film gate using Newton's vertical FOV.
        camera.fov = np.rad2deg(2 * np.arctan(18 * camera.height / (camera.width * (39.6 + 1.8 * w))))
        self.last_pose = self._pose(camera)
