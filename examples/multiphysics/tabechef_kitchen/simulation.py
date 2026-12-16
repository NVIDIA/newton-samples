# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frame stepping and passive hinge setup shared by the OpenBox controllers."""

import warp as wp


def set_hinge_friction(b, hinge):
    # Static friction holds the initial gap without a position drive.
    for key, values in (("solreffriction", (0.004, 1.0)), ("solimpfriction", (0.9999, 0.9999, 0.001, 0.5, 2))):
        attr = b.custom_attributes[f"mujoco:{key}"]
        if attr.values is None:
            attr.values = {}
        attr.values[b.joint_qd_start[hinge]] = attr.dtype(*values)


class OpenBoxSimulation:
    def __init__(self, viewer, device, *, ticks_per_frame, control_dt, substeps):
        self.viewer = viewer
        self.device = wp.get_device(device) if device else wp.get_preferred_device()
        self.frame = 0
        self.pipeline = None  # Omit Newton collision detection when MuJoCo owns contacts.
        self._ticks_per_frame = ticks_per_frame
        self._substeps = substeps
        self._dt = control_dt / substeps

    def _capture_frame(self):
        self.graph = None
        if self.device.is_cuda:
            # An even number of substeps leaves the live state in the same buffer on replay.
            with wp.ScopedDevice(self.device), wp.ScopedCapture(device=self.device) as capture:
                self._simulate_frame()
            self.graph = capture.graph

    def _simulate_frame(self):
        for _ in range(self._ticks_per_frame):
            self._set_target()
            for i in range(self._substeps):
                self.state.clear_forces()
                self.viewer.apply_forces(self.state)
                if self.pipeline is not None:
                    self.pipeline.collide(self.state, self.contacts)
                self.solver.step(
                    self.state,
                    self.next_state,
                    self.control,
                    self.contacts,
                    self._dt,
                    observables=self.observables if i == self._substeps - 1 else None,
                )
                self.state, self.next_state = self.next_state, self.state
            self._observe()  # Contact events gate the very next control tick.

    def step(self):
        if self.graph is None:
            self._simulate_frame()
        else:
            wp.capture_launch(self.graph)
        self.frame += 1
