# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 DavidLXu and contributors

"""Active rest-length control using rope strain only, with no hand targets."""

import numpy as np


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
