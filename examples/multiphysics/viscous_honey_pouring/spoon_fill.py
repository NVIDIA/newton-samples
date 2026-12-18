# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inlet-side display surface. Only the discharged material enters the MPM solver."""

import numpy as np
import warp as wp


class ScoopFill:
    """A rounded pool confined to the procedural scoop's inner floor and side walls."""

    def __init__(self, device):
        angle = np.arange(40) * (2 * np.pi / 40)
        self.rim = np.column_stack((np.cos(angle), np.sin(angle)))
        n = len(angle)
        i = np.arange(n)
        j = (i + 1) % n
        top = np.full(n, 2 * n)
        faces = ((i, j, i + n), (j, j + n, i + n), (i + n, j + n, top), (j, i, top + 1))
        self.indices = wp.array(
            np.vstack([np.column_stack(tri) for tri in faces]).ravel(), dtype=wp.int32, device=device
        )
        self.points = wp.empty(2 * n + 2, dtype=wp.vec3, device=device)
        self.visible = False

    def render(self, viewer, center, rotation, remaining, approach, color):
        if not remaining and not self.visible:
            return
        if remaining:
            self.points.assign((center + rotation.apply(self._vertices(remaining, approach))).astype(np.float32))
        self.visible = bool(remaining)
        viewer.log_mesh(
            "/spoon_fill", self.points, self.indices, dynamic=True, color=color, roughness=0.15, hidden=not self.visible
        )

    def _vertices(self, remaining, approach):
        # Contract toward the outlet. Footprint area times depth is proportional to inventory.
        scale = remaining ** (1 / 3)
        xy = self.rim * [0.036, 0.0145] * scale
        xy[:, 0] += 0.039 - 0.036 * scale
        floor = 0.0021
        top = floor + scale * (0.008 + approach * 0.003 * self.rim[:, 0])
        return np.vstack(
            (
                np.column_stack((xy, np.full(len(xy), floor))),
                np.column_stack((xy, top)),
                [xy[:, 0].mean(), 0, floor + 0.009 * scale],
                [xy[:, 0].mean(), 0, floor],
            )
        )
