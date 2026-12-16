# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint references for probing one edge patch, regrasping another, and following the hinge."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HINGE = np.array([0.48, 0.075, 0.17])
LENGTH = 0.18
OPEN_GOAL = 131.5  # TabeChef: upper 90 minus closed -42, less 0.5 degrees.
FPS = 60
CONTROL_HZ = 120
FRAMES = 450
PROBE_END, TRANSFER_END, PINCH_END = 2.0, 2.85, 3.75


def joint_references(urdf):
    # The pinned FR3 chain has seven local-Z revolutes followed by three fixed TCP offsets.
    robot = ET.parse(urdf)
    chain, limits = [], []
    for name in [*(f"fr3_joint{i}" for i in range(1, 9)), "fr3_hand_joint", "fr3_hand_tcp_joint"]:
        joint = robot.find(f"./joint[@name='{name}']")
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        transform[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        chain.append(transform)
        if joint.get("type") == "revolute":
            limit = joint.find("limit")
            limits.append([float(limit.get("lower")), float(limit.get("upper"))])

    def tcp(q):
        pose = np.eye(4)
        for i, origin in enumerate(chain):
            pose = pose @ origin
            if i < len(q):
                c, s = np.cos(q[i]), np.sin(q[i])
                pose[:3, :3] = pose[:3, :3] @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        return pose

    def error(joints, position, rotation, seed):
        pose = tcp(joints)
        return np.r_[
            pose[:3, 3] - position,
            0.24 * Rotation.from_matrix(rotation @ pose[:3, :3].T).as_rotvec(),
            0.0003 * (joints - seed),
        ]

    # time, reference opening (deg), lateral patch, insertion, height, finger half-gap (m).
    # Reference openings define TCP goals only: the passive lid is never assigned or driven.
    keys = [
        (0, 3, -0.045, -0.077, 0.018, 0.035),
        (0.65, 3, -0.045, -0.016, 0.022, 0.028),
        (1.15, 3, -0.045, 0.003, 0.022, 0.028),
        (PROBE_END, 8.5, -0.045, 0.003, 0.024, 0.028),
        (2.3, 8.5, -0.045, -0.040, 0.018, 0.033),
        (TRANSFER_END, 8.5, 0.040, -0.040, 0.002, 0.025),
        (3.3, 8.5, 0.040, 0.005, 0, 0.020),
        (PINCH_END, 8.5, 0.040, 0.005, 0, 0.0025),
        *(
            (PINCH_END + (a - 8.5) / 38, a, 0.040, 0.005, 0, 0.0025)
            for a in (18, 28, 38, 48, 58, 68, 78, 88, 98, 108, 118, 128, 132.1)
        ),
    ]
    q = np.array([0.8, -0.6, -1.6, -1.9, 0.0, 2.0, -1.8])
    rows = []
    for _, angle, patch, insertion, height, gap in keys:
        lid_frame = Rotation.from_euler("x", -angle, degrees=True).as_matrix()
        position = HINGE + lid_frame @ [patch, -LENGTH + insertion, height]
        rotation = lid_frame @ [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]

        solution = least_squares(error, q, args=(position, rotation, q), bounds=np.array(limits).T, max_nfev=100)
        if np.linalg.norm(solution.fun[:3]) > 0.001 or np.linalg.norm(solution.fun[3:6]) > 0.0024:
            raise ValueError(f"FR3 IK cannot reach lid waypoint at {angle} degrees")
        q = solution.x
        rows.append(np.r_[q, gap, gap])
    times = np.array(keys)[:, 0]
    ticks = np.minimum(np.arange(FRAMES * CONTROL_HZ // FPS + 1) / CONTROL_HZ, times[-1])
    return PchipInterpolator(times, rows)(ticks).astype(np.float32)
