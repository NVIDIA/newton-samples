# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ..hand import Hand, default_urdf
from ..motion import DATA, PickupMotion, RecordedMotion, TimeScaledMotion


def reference_kinematics(current, previous, local_com, dt):
    rotation = Rotation.from_matrix(current[:, :3, :3])
    old_rotation = Rotation.from_matrix(previous[:, :3, :3])
    poses = np.column_stack((current[:, :3, 3], rotation.as_quat()))
    displacement = (rotation.apply(local_com) + current[:, :3, 3]) - (
        old_rotation.apply(local_com) + previous[:, :3, 3]
    )
    return poses, np.column_stack((displacement, (rotation * old_rotation.inv()).as_rotvec())) / dt


@pytest.mark.parametrize("pickup", [False, True])
def test_frame_matches_scalar_substeps(pickup):
    hand = Hand(default_urdf())
    base = RecordedMotion(hand, DATA / ("forward_motion.json" if pickup else "inverse_motion.json"))
    motion = TimeScaledMotion(PickupMotion(base) if pickup else base, 1.25)
    # The first sample jumps from a different pose. Subsequent frames exercise
    # stationary substeps, forward and backward jumps, and single-substep frames.
    previous = hand.fk(motion.sample(2.73)[0])
    links = list(reversed(previous))
    com = np.random.default_rng(72).uniform(-0.03, 0.03, (len(links), 3)).astype(np.float32)
    dt = 1 / (30 * 96)
    knots = np.r_[base.ends, [t for t, _ in PickupMotion.knots], 4.30, 4.50]
    times = np.sort(np.r_[knots, knots - 1e-7, knots + 1e-7, -1, 4.22, 4.37, base.duration + 1]) / motion.speed
    for frame in (times, np.full(3, 4.18 / motion.speed), [0.1]):
        q, phase, last, poses, velocities = hand.frame_kinematics(motion, frame, previous, links, com, dt)
        assert poses.shape == (len(frame), len(links), 7)
        assert velocities.shape == (len(frame), len(links), 6)
        assert poses.dtype == velocities.dtype == np.float32
        assert poses.flags.c_contiguous and velocities.flags.c_contiguous
        for k, t in enumerate(frame):
            angles, label = motion.sample(t)
            current = hand.fk(angles)
            expected_pose, expected_vel = reference_kinematics(
                np.stack([current[n] for n in links]), np.stack([previous[n] for n in links]), com, dt
            )
            np.testing.assert_allclose(poses[k], expected_pose.astype(np.float32), atol=1e-7, rtol=1e-6)
            np.testing.assert_allclose(velocities[k], expected_vel.astype(np.float32), atol=1e-7, rtol=1e-6)
            previous = current
        assert phase == label
        np.testing.assert_array_equal(q, angles)
        assert last.keys() == current.keys()
        for name in current:
            np.testing.assert_allclose(last[name], current[name], atol=1e-14, rtol=0)
        previous = last
