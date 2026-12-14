# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import newton.viewer
import numpy as np
import pytest
import warp as wp

from ..example_revo3_cat_cradle import Example, palm_crossings
from ..hand import Hand, default_urdf
from ..motion import DATA, RecordedMotion


def test_forward_reverse_joint_continuity():
    hand = Hand(default_urdf())
    forward = RecordedMotion(hand)
    reverse = RecordedMotion(hand, DATA / "inverse_motion.json")
    assert len(hand.names) == 21
    np.testing.assert_allclose(forward.sample(forward.duration)[0], reverse.sample(0)[0], atol=1e-8)
    np.testing.assert_allclose(forward.sample(0)[0], reverse.sample(reverse.duration)[0], atol=1e-8)


def check_pickup():
    viewer = newton.viewer.ViewerNull()
    try:
        example = Example(viewer, Example.create_parser().parse_args([]))
        sim = example.sim
        assert palm_crossings(sim.initial_positions) == 0
        assert np.all(sim.model.particle_mass.numpy() > 0)
        # Resume the default CPU run immediately before the pickup window. Only
        # particle positions, velocities and controlled spring lengths are saved.
        # FK is evaluated at the same instant for the next substep's velocities.
        with np.load(Path(__file__).with_name("pickup_start.npz")) as frame:
            example.frame = int(frame["frame"])
            sim.t = example.frame / sim.config.fps
            sim.q, sim.phase = sim.motion.sample(sim.t)
            sim.transforms = sim.hand.fk(sim.q)
            sim.state.particle_q.assign(frame["q"])
            sim.state.particle_qd.assign(frame["qd"])
            sim.rest_lengths = frame["rest"]
        end_frame = int(np.floor(5.2 * sim.config.fps / sim.motion.speed))
        for _ in range(example.frame, end_frame):
            example.step()
        assert example.lift > 0.025
        first_contact_frame = int(np.ceil(4.6 * sim.config.fps / sim.motion.speed))
        assert len(example.pickup_gaps) == end_frame - first_contact_frame + 1
        assert min(example.pickup_gaps) > -0.0005
        assert max(example.pickup_gaps) < 0.001
        assert example.max_stretch < 1.2
    finally:
        viewer.close()


def test_cpu_strand_pickup():
    with wp.ScopedDevice("cpu"):
        check_pickup()


@pytest.mark.cuda
def test_cuda_strand_pickup(cuda_device):
    check_pickup()
