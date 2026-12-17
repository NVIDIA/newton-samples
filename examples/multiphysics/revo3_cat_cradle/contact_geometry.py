# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 DavidLXu and contributors

"""Capsules fitted to official visual bounds, shared by contact and placement."""

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "little")
SEGMENTS = ("MCP", "PIP", "DIP")


def finger_capsule(finger, segment, side="left"):
    # center, radius, half cylinder length; meters in the URDF link frame.
    if finger == "thumb":
        center, radius, half_height = {
            "MCP": ((-0.00135, -0.0218, 0.0001), 0.0145, 0.0140),
            "PIP": ((-0.0006, -0.0161, 0.00015), 0.0116, 0.0120),
            "DIP": ((-0.0018, -0.0139, 0.0003), 0.0115, 0.0090),
        }[segment]
        center = np.array(center)
        if side == "right":
            center[1] *= -1
        axis = np.array([0.0, 1.0, 0.0])
    else:
        center, radius, half_height = {
            "MCP": ((-0.00025, 0.0, 0.0230), 0.0123, 0.0191),
            "PIP": ((-0.00025, 0.0, 0.0150), 0.0108, 0.0113),
            "DIP": ((-0.0011, 0.0, 0.0115), 0.0105, 0.0080),
        }[segment]
        center = np.array(center)
        axis = np.array([0.0, 0.0, 1.0])
    return center, axis, radius, half_height


def _spine_offsets(points, transform, center, axis, half):
    offsets = (points - transform[:3, 3]) @ transform[:3, :3] - center
    return offsets - np.clip(offsets @ axis, -half, half)[:, None] * axis


def clear_initial_intersections(points, transforms, side, rope_radius):
    """One-time geometric placement, never called while integrating motion."""
    p = points.astype(np.float64).copy()
    for _ in range(8):
        for finger in FINGERS:
            for segment in SEGMENTS:
                center, axis, radius, half_height = finger_capsule(finger, segment, side)
                tf = transforms[f"{side}_{finger}_{segment}_link"]
                delta = _spine_offsets(p, tf, center, axis, half_height)
                distance = np.linalg.norm(delta, axis=1)
                required = radius + rope_radius + 0.00015
                inside = distance < required
                if np.any(inside):
                    direction = delta[inside] / np.maximum(distance[inside, None], 1e-12)
                    p[inside] += ((required - distance[inside])[:, None] * direction) @ tf[:3, :3].T
    return p.astype(np.float32)


def capsule_gap(points, transform, finger, segment, rope_radius):
    """Minimum signed rope-to-capsule surface distance in the link frame."""
    center, axis, radius, half = finger_capsule(finger, segment)
    offsets = _spine_offsets(points, transform, center, axis, half)
    return float(np.linalg.norm(offsets, axis=1).min() - radius - rope_radius)
