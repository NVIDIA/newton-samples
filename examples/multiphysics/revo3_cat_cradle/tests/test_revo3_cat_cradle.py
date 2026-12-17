# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import newton.viewer
import numpy as np
import pytest
import warp as wp

from ..example_revo3_cat_cradle import MIN_PICKUP_LIFT_M, Example, palm_crossings
from ..hand import Hand, default_urdf
from ..motion import DATA, RecordedMotion
from ..sim import Config, Simulation


def test_forward_reverse_joint_continuity():
    hand = Hand(default_urdf())
    forward = RecordedMotion(hand)
    reverse = RecordedMotion(hand, DATA / "inverse_motion.json")
    assert len(hand.names) == 21
    np.testing.assert_allclose(forward.sample(forward.duration)[0], reverse.sample(0)[0], atol=1e-8)
    np.testing.assert_allclose(forward.sample(0)[0], reverse.sample(reverse.duration)[0], atol=1e-8)


def test_forward_to_inverse_handoff(monkeypatch):
    with wp.ScopedDevice("cpu"):
        viewer = newton.viewer.ViewerNull()
        try:
            example = Example(viewer, Example.create_parser().parse_args([]))
            sim = example.sim
            fps = sim.config.fps
            # Exercise just the last forward frame and the first inverse frame.
            example.frame = round(example.forward.duration * fps) - 1
            sim.t = example.frame / fps
            sim.q, sim.phase = example.forward.sample(sim.t)
            sim.transforms = sim.hand.fk(sim.q)
            example.step()
            assert sim.motion is example.forward
            assert sim.t == pytest.approx(example.forward.duration)
            assert example.turn_crossings is not None

            positions = sim.state.particle_q.numpy().copy()
            velocities = sim.state.particle_qd.numpy().copy()
            rest = sim.rest_lengths.copy()
            advance = sim.advance

            def check_then_advance(t):
                # Check before the inverse solver step changes the rope again.
                assert sim.motion is example.inverse
                np.testing.assert_array_equal(sim.state.particle_q.numpy(), positions)
                np.testing.assert_array_equal(sim.state.particle_qd.numpy(), velocities)
                np.testing.assert_array_equal(sim.rest_lengths, rest)
                advance(t)

            monkeypatch.setattr(sim, "advance", check_then_advance)
            example.step()
            assert sim.t == pytest.approx(1 / fps)
        finally:
            viewer.close()


def check_pickup():
    viewer = newton.viewer.ViewerNull()
    try:
        example = Example(viewer, Example.create_parser().parse_args([]))
        sim = example.sim
        assert palm_crossings(sim.initial_positions) == 0
        assert np.all(sim.model.particle_mass.numpy() > 0)
        assert sim.model.joint_count == 0
        assert np.all(sim.model.body_flags.numpy() == int(newton.BodyFlags.KINEMATIC))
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
        # The solver must still return the commanded finger pose, even
        # though there are no free joints or rigid/rigid constraints.
        np.testing.assert_allclose(
            sim.state.body_q.numpy(), [list(sim.as_warp(sim.transforms[name])) for name in sim.proxy_links], atol=1e-6
        )
        assert example.lift > MIN_PICKUP_LIFT_M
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


@pytest.mark.cuda
def test_cuda_graph_replay_odd_substeps(cuda_device):
    hand = Hand(default_urdf())
    # Exercise both graph directions across frames; keep the original dt and
    # a moving finger trajectory, without needing a complete motion replay.
    config = Config(device="cuda:0", fps=960, substeps=3, iterations=2, adaptive_length=False)
    sim = Simulation(hand, config)
    reference = Simulation(hand, config)
    reference.cuda_stepper = None
    start = 4.2 / sim.motion.speed
    for s in (sim, reference):
        s.t = start
        s.q, s.phase = s.motion.sample(start)
        s.transforms = s.hand.fk(s.q)
    for frame, move in enumerate((True, True, False), 1):
        t = start + frame / config.fps
        sim.advance(t, move)
        reference.advance(t, move)
        assert sim.t == reference.t
        np.testing.assert_allclose(sim.state.body_q.numpy(), reference.state.body_q.numpy(), atol=1e-6)
        np.testing.assert_allclose(sim.state.body_qd.numpy(), reference.state.body_qd.numpy(), atol=1e-5)
        np.testing.assert_allclose(sim.state.particle_q.numpy(), reference.state.particle_q.numpy(), atol=1e-5)


@pytest.mark.cuda
def test_cuda_without_memory_pool(cuda_device):
    with wp.ScopedMempool("cuda:0", False):
        sim = Simulation(Hand(default_urdf()), Config(device="cuda:0", substeps=2, fps=1440, iterations=2))
        sim.advance(1 / sim.config.fps)
        assert not sim.cuda_stepper.graphs
        assert sim.cuda_stepper.index.numpy()[0] == 2
        assert np.all(np.isfinite(sim.state.particle_q.numpy()))
