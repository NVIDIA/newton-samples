# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 DavidLXu and contributors

"""Active rest-length control using rope strain only, with no hand targets."""

import numpy as np
import warp as wp


def tensioned_lengths(edge_lengths, stiffness, force=0.08, take_up_m=0.0):
    """Apply a loop-wide take-up offset to the nominal tension target."""
    target = np.maximum(edge_lengths - force / stiffness, edge_lengths / 1.08)
    target *= 1.0 - take_up_m / target.sum()
    return target


def adjust_lengths(points, rest, initial, stiffness, dt, take_up_m=0.0, force=0.08):
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    target = tensioned_lengths(lengths, stiffness, force=force, take_up_m=take_up_m)
    target = np.clip(target, initial * 0.25, initial * 2.0)
    # Take-up rate is total loop length per second, distributed by initial
    # edge length. Payout immediately releases excess load (an ideal active
    # actuator), instead of fighting a rapidly moving kinematic finger.
    weights = initial / initial.sum()
    result = rest + np.maximum(target - rest, -0.30 * dt * weights)
    total = result.sum()
    result *= np.clip(total, 0.20, 0.70) / total
    return result.astype(np.float32)


@wp.kernel
def _update_lengths(
    points: wp.array[wp.vec3],
    rest: wp.array[float],
    initial: wp.array[float],
    weights: wp.array[float],
    targets: wp.array[float],
    stiffness: float,
    dt: float,
    take_up_m: float,
    force: float,
):
    # One cooperative block keeps both loop-wide sums in the same launch.
    # Lanes stride over longer loops (or all edges on a single-lane CPU).
    _, lane = wp.tid()
    n = initial.shape[0]
    target_sum = wp.float32(0.0)
    for i in range(lane, n, wp.block_dim()):
        length = wp.length(points[(i + 1) % n] - points[i])
        target = wp.max(length - force / stiffness, length / 1.08)
        targets[i] = target
        target_sum += target

    scale = 1.0 - take_up_m / wp.tile_sum(wp.tile(target_sum))[0]
    result_sum = wp.float32(0.0)
    for i in range(lane, n, wp.block_dim()):
        target = wp.clamp(targets[i] * scale, initial[i] * 0.25, initial[i] * 2.0)
        old = rest[i]
        result = old + wp.max(target - old, -0.30 * dt * weights[i])
        rest[i] = result
        result_sum += result

    total = wp.tile_sum(wp.tile(result_sum))[0]
    budget_scale = wp.clamp(total, 0.20, 0.70) / total
    for i in range(lane, n, wp.block_dim()):
        rest[i] *= budget_scale


class DeviceTension:
    """Adaptive controller for one closed loop; initial lengths are supplied on the host."""

    def __init__(self, initial, device):
        initial = np.asarray(initial, dtype=np.float32)
        if initial.ndim != 1 or initial.size == 0:
            raise ValueError("initial must be a nonempty vector of stretch spring lengths")
        self.device = wp.get_device(device)
        self.initial = wp.array(initial, dtype=float, device=self.device, copy=True)
        self.weights = wp.array(initial / initial.sum(), dtype=float, device=self.device)
        self.targets = wp.empty_like(self.initial)

    def update(self, points, spring_rest_length, stiffness, dt, take_up_m=0.0, force=0.08):
        """Update the stretch spring prefix in place, without copying or synchronizing."""
        n = self.initial.shape[0]
        if points.shape[0] < n or spring_rest_length.shape[0] < n:
            raise ValueError(f"expected at least {n} points and stretch springs")
        wp.launch_tiled(
            _update_lengths,
            dim=1,
            inputs=[
                points,
                spring_rest_length,
                self.initial,
                self.weights,
                self.targets,
                stiffness,
                dt,
                take_up_m,
                force,
            ],
            block_dim=256 if self.device.is_cuda else 1,
            device=self.device,
        )
