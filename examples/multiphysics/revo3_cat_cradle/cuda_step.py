# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay one XPBD substep with frame-batched hand commands on CUDA."""

import warp as wp

from .tension import DeviceTension


@wp.kernel
def _set_hand(
    index: wp.array[int],
    poses: wp.array2d[wp.transform],
    velocities: wp.array2d[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    body = wp.tid()
    body_q[body] = poses[index[0], body]
    body_qd[body] = velocities[index[0], body]


@wp.kernel
def _finish_substep(index: wp.array[int], peak: wp.array[int], count: wp.array[int]):
    index[0] += 1
    peak[0] = wp.max(peak[0], count[0])


class CudaFrameStepper:
    def __init__(self, sim):
        device = sim.model.device
        shape = (sim.config.substeps, len(sim.proxy_links))
        self.poses = wp.empty(shape, dtype=wp.transform, device=device)
        self.velocities = wp.empty(shape, dtype=wp.spatial_vector, device=device)
        self.index = wp.zeros(1, dtype=int, device=device)
        self.peak = wp.zeros_like(self.index)
        self.tension = DeviceTension(sim.initial_rest_lengths, device) if sim.config.adaptive_length else None
        # Graph arguments point at fixed buffers. Cache one graph for each
        # ping-pong direction so odd substep counts work across frame boundaries.
        self.graphs = {}

    def advance(self, sim, poses, velocities, dt):
        with wp.ScopedDevice(sim.model.device):
            self.poses.assign(poses)
            self.velocities.assign(velocities)
            if self.tension is not None:
                # The host-visible frame state can also be restored from a checkpoint.
                sim.stretch_rest_lengths.assign(sim.rest_lengths)
            self.index.zero_()
            self.peak.zero_()
            # XPBD allocates scratch buffers inside step(). Warp can capture
            # those allocations only with a CUDA memory pool enabled.
            capture_supported = wp.is_mempool_enabled(sim.model.device) and not wp.config.verify_cuda
            for _ in range(sim.config.substeps):
                if capture_supported:
                    if sim.state not in self.graphs:
                        with wp.ScopedCapture() as capture:
                            self._substep(sim, dt)
                        self.graphs[sim.state] = capture.graph
                    wp.capture_launch(self.graphs[sim.state])
                else:
                    self._substep(sim, dt)
                sim.state, sim.next = sim.next, sim.state
            if self.peak.numpy()[0] > sim.contact_capacity:
                raise RuntimeError("Soft contact buffer overflow; increase contact_capacity")
            if self.tension is not None:
                sim.rest_lengths = sim.stretch_rest_lengths.numpy()

    def _substep(self, sim, dt):
        c = sim.config
        wp.launch(
            _set_hand,
            dim=len(sim.proxy_links),
            inputs=[self.index, self.poses, self.velocities, sim.state.body_q, sim.state.body_qd],
        )
        sim.state.clear_forces()
        if self.tension is not None:
            self.tension.update(
                sim.state.particle_q,
                sim.model.spring_rest_length,
                c.stretch_stiffness,
                dt,
                c.adaptive_take_up_m,
                c.adaptive_tension_n,
            )
        sim.pipeline.collide(sim.state, sim.contacts)
        wp.launch(_finish_substep, dim=1, inputs=[self.index, self.peak, sim.contacts.soft_contact_count])
        sim.solver.step(sim.state, sim.next, sim.control, sim.contacts, dt)
