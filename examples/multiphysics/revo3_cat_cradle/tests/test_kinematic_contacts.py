# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import newton
import numpy as np
import pytest
import warp as wp

from ..hand import Hand, default_urdf
from ..kinematic_contacts import WorldContacts
from ..rope_solver import RopeSolverXPBD
from ..sim import Config, Simulation


def test_world_contacts_preserve_collision_records():
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        body = builder.add_link(com=(1, 0, 0), lock_inertia=True, is_kinematic=True)
        ground = builder.add_ground_plane()
        shape = builder.add_shape_sphere(body, radius=1.0)
        model = builder.finalize(device="cpu")
        state = model.state()
        rot = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), np.pi / 2)
        state.body_q.assign([wp.transform((3, 4, 5), rot)])
        state.body_qd.assign([[4, 5, 6, 0, 0, 3]])

        local = newton.Contacts(rigid_contact_max=0, soft_contact_max=2, device="cpu")
        fields = {
            "soft_contact_count": [2],
            "soft_contact_shape": [shape, ground],
            "soft_contact_particle": [8, 3],
            "soft_contact_normal": [[0, 1, 0], [0, 0, 1]],
            "soft_contact_body_pos": [[1, 2, 0], [7, 8, 0]],
            "soft_contact_body_vel": [[1, 0, 2], [0, -2, 0]],
        }
        for name, values in fields.items():
            getattr(local, name).assign(values)
        world = WorldContacts(local).update(model, state)

        # The rotated arm from COM to contact is (-2, 0, 0), so spin adds
        # (0, -6, 0) and the rotated local surface velocity adds (0, 1, 2).
        np.testing.assert_allclose(world.soft_contact_body_pos.numpy(), [[1, 5, 5], [7, 8, 0]], atol=1e-6)
        np.testing.assert_allclose(world.soft_contact_body_vel.numpy(), [[4, 0, 8], [0, -2, 0]], atol=1e-6)
        for name, values in fields.items():
            np.testing.assert_array_equal(getattr(local, name).numpy(), values)
            if name not in ("soft_contact_body_pos", "soft_contact_body_vel"):
                np.testing.assert_array_equal(getattr(world, name).numpy(), values)


@pytest.mark.parametrize("adaptive", [False, True], ids=["fixed", "adaptive"])
def test_bodyless_advance_matches_full_model(adaptive, monkeypatch):
    with wp.ScopedDevice("cpu"):
        # Keep the recorded substep dt, but expose each ping-pong state as a frame.
        config = Config(device="cpu", fps=2880, substeps=1, iterations=4, adaptive_length=adaptive, friction=0.42)
        hand = Hand(default_urdf())
        sim, reference = Simulation(hand, config), Simulation(hand, config)
        scene, rope = sim.model, sim.solver.model
        assert scene.body_count > 0 and rope.body_count == 0 and rope.joint_count == 0
        np.testing.assert_array_equal(rope.shape_body.numpy(), -np.ones(scene.shape_count))
        for field in ("shape_type", "shape_scale", "shape_material_mu"):
            np.testing.assert_array_equal(getattr(rope, field).numpy(), getattr(scene, field).numpy())
        np.testing.assert_allclose(rope.shape_material_mu.numpy(), config.friction)

        # Use ordinary scene states and unconverted collision records for the
        # full-model reference, independently integrating its prescribed bodies.
        reference.next = reference.model.state()
        solver = RopeSolverXPBD(
            reference.model,
            iterations=config.iterations,
            soft_body_relaxation=0.65,
            soft_contact_relaxation=config.contact_relaxation,
        )
        control = reference.model.control()
        monkeypatch.setattr(
            reference,
            "solve_rope",
            lambda dt: solver.step(reference.state, reference.next, control, reference.contacts, dt),
        )
        with np.load(Path(__file__).with_name("pickup_start.npz")) as checkpoint:
            start = int(checkpoint["frame"]) / 30  # Original recording fps.
            for run in (sim, reference):
                run.t = start
                run.q, run.phase = run.motion.sample(start)
                run.transforms = hand.fk(run.q)
                run.state.particle_q.assign(checkpoint["q"])
                run.state.particle_qd.assign(checkpoint["qd"])
                if adaptive:
                    run.rest_lengths = checkpoint["rest"].copy()

        for frame in (1, 2):
            t = start + frame / config.fps
            sim.advance(t)
            reference.advance(t)
            count = int(reference.contacts.soft_contact_count.numpy()[0])
            ids = reference.contacts.soft_contact_shape.numpy()[:count]
            assert np.any(reference.model.shape_body.numpy()[ids] >= 0)
            np.testing.assert_allclose(sim.state.particle_q.numpy(), reference.state.particle_q.numpy(), atol=1e-7)
            np.testing.assert_allclose(sim.state.particle_qd.numpy(), reference.state.particle_qd.numpy(), atol=2e-4)
