# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import newton
import newton.viewer
import numpy as np
import pytest
import warp as wp

from examples.cable.cable_pile import example_cable_pile as cable_pile
from examples.cable.cable_pile.broad_phase_bvh import BroadPhaseBVH


def candidate_pairs(pipeline):
    """Return the shape pairs that the pipeline's broad phase found in the last collision pass."""
    count = int(pipeline.broad_phase_pair_count.numpy()[0])
    return {tuple(pair) for pair in pipeline.broad_phase_shape_pairs.numpy()[:count].tolist()}


def sample_cable(layout, cable, subdivisions=4):
    """Return points along a cable's centerline, ``subdivisions`` per segment."""
    points = layout.cable_points(cable)
    t = np.linspace(0.0, 1.0, subdivisions, endpoint=False)
    return (points[:-1, None] + (points[1:] - points[:-1])[:, None] * t[None, :, None]).reshape(-1, 3)


@pytest.mark.parametrize(("num_cables", "length", "segments"), [(1, 1.5, 40), (7, 0.6, 12), (30, 3.0, 90)])
def test_layout_matches_configuration(num_cables, length, segments):
    layout = cable_pile.create_pile_layout(num_cables, length, segments)
    assert len(layout) == num_cables
    for cable in range(num_cables):
        points = layout.cable_points(cable)
        assert points.shape == (segments + 1, 3)
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        np.testing.assert_allclose(segment_lengths, length / segments, rtol=1.0e-9)


def test_layout_is_random_but_reproducible():
    layout = cable_pile.create_pile_layout(12, 1.5, 40, seed=3)
    cables = [layout.cable_points(i) for i in range(12)]
    repeat = cable_pile.create_pile_layout(12, 1.5, 40, seed=3)
    for i, points in enumerate(cables):
        np.testing.assert_array_equal(points, repeat.cable_points(i))
    other = cable_pile.create_pile_layout(12, 1.5, 40, seed=4)
    assert not np.allclose(cables[0], other.cable_points(0))

    # Orientation: end-to-end directions are spread over the sphere.
    directions = np.array([(p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0]) for p in cables])
    assert np.abs(directions @ directions.T)[np.triu_indices(12, k=1)].mean() < 0.75
    # Winding: the end-to-end distance shrinks as a cable coils up.
    spans = np.array([np.linalg.norm(p[-1] - p[0]) for p in cables])
    assert spans.max() - spans.min() > 0.2
    # Height: cables are released across the height range.
    assert np.ptp(layout.positions[:, 2]) > 1.0


@pytest.mark.parametrize(
    ("num_cables", "length", "segments", "radius"),
    [(40, 2.0, 50, 0.02), (60, 1.0, 10, 0.004), (30, 1.0, 10, 0.05)],
)
def test_layout_starts_without_overlap(num_cables, length, segments, radius):
    layout = cable_pile.create_pile_layout(
        num_cables, length, segments, cable_radius=radius, max_windings=8.0, drop_height=0.5
    )
    samples = [sample_cable(layout, i) for i in range(num_cables)]
    # Every capsule starts above the drop height.
    assert min(points[:, 2].min() for points in samples) >= 0.5 + radius - 1.0e-9
    # Centerlines of different cables are more than a diameter apart.
    for i in range(num_cables):
        for j in range(i + 1, num_cables):
            distance = np.linalg.norm(samples[i][:, None] - samples[j][None], axis=2)
            assert distance.min() > 2.0 * radius
    # Non-neighboring segments of one cable stay clear of each other.
    for i in range(num_cables):
        points = layout.cable_points(i)
        distance = np.linalg.norm(points[:, None] - points[None], axis=2)
        a, b = np.indices(distance.shape)
        assert distance[np.abs(a - b) > 6].min() > 2.0 * radius


def test_large_piles_share_coil_shapes():
    small = cable_pile.create_pile_layout(5, 1.5, 40)
    assert len(small.shapes) == 5
    np.testing.assert_array_equal(small.shape_index, np.arange(5))
    large = cable_pile.create_pile_layout(300, 1.5, 40)
    assert len(large.shapes) == cable_pile.WINDING_VARIANTS
    assert set(large.shape_index) == set(range(cable_pile.WINDING_VARIANTS))
    # The release column stays far shorter than stacking the cables end to end.
    assert large.top < 0.25 * 300 * 1.5


def test_coil_shape_options():
    layout = cable_pile.create_pile_layout(20, 1.5, 40, min_windings=2.0, max_windings=2.0, winding_variants=4)
    assert len(layout.shapes) == 4
    # Every cable is coiled, so none spans its full length.
    spans = [np.linalg.norm(points[-1] - points[0]) for points in layout.shapes]
    assert max(spans) < 0.9 * 1.5

    # Adjacent turns of a tight coil are at least the minimum pitch apart.
    points = cable_pile.helix_points(1.5, 60, 3.0, coil_fraction=0.98, radius=0.012, min_pitch_diameters=6.0)
    axis_length = np.ptp(points[:, 2])
    assert axis_length / 3.0 >= 6.0 * 0.024 - 1.0e-9

    # A looser packing fraction widens the default drop zone.
    loose = cable_pile.create_pile_layout(400, 1.5, 40, packing_fraction=0.05)
    dense = cable_pile.create_pile_layout(400, 1.5, 40, packing_fraction=0.5)
    loose_radius = np.linalg.norm(loose.positions[:, :2], axis=1).max()
    dense_radius = np.linalg.norm(dense.positions[:, :2], axis=1).max()
    assert loose_radius > 1.5 * dense_radius


@pytest.mark.parametrize("windings", [0.0, 0.5, 3.0, 50.0])
def test_helix_points(windings):
    points = cable_pile.helix_points(1.5, 40, windings, coil_fraction=0.9, radius=0.012)
    np.testing.assert_allclose(points.mean(axis=0), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1).sum(), 1.5)
    span = np.linalg.norm(points[-1] - points[0])
    assert span == pytest.approx(1.5) if windings == 0.0 else span < 1.5


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_cables": 0}, "num_cables"),
        ({"segments": 1}, "segments"),
        ({"segments": 500}, "segments"),
        # A 1.5 m cable of 12 mm radius holds at most 62 segments of one diameter.
        ({"segments": 63}, "segments"),
        ({"cable_length": 0.0}, "cable_length"),
        ({"cable_radius": -1.0}, "cable_radius"),
        ({"max_windings": -1.0}, "max_windings"),
        ({"min_windings": 5.0}, "min_windings"),
        ({"winding_variants": 0}, "winding_variants"),
        ({"packing_fraction": 0.0}, "packing_fraction"),
        ({"min_pitch_diameters": 0.0}, "min_pitch_diameters"),
        ({"height_range": 0.0}, "height_range"),
        ({"drop_height": -1.0}, "drop_height"),
        ({"spawn_radius": -1.0}, "spawn_radius"),
    ],
)
def test_invalid_configuration(kwargs, message):
    config = {"num_cables": 4, "cable_length": 1.5, "segments": 40} | kwargs
    with pytest.raises(ValueError, match=message):
        cable_pile.create_pile_layout(**config)


def test_bvh_broad_phase_matches_sweep_and_prune():
    rng = np.random.default_rng(0)
    # Each world holds spheres packed closely enough to overlap, one body with two
    # shapes, a static box, and its own ground plane.
    world = newton.ModelBuilder()
    world.add_ground_plane()
    world.add_shape_box(-1, xform=wp.transform((0.0, 0.0, 0.3), wp.quat_identity()), hx=0.3, hy=0.3, hz=0.05)
    for position in rng.uniform(-0.5, 0.5, size=(40, 3)) + (0.0, 0.0, 0.5):
        body = world.add_body(xform=wp.transform(tuple(position), wp.quat_identity()))
        world.add_shape_sphere(body, radius=0.08)
    world.add_shape_sphere(body, xform=wp.transform((0.1, 0.0, 0.0), wp.quat_identity()), radius=0.08)

    # A plane and a static box that are not in any world collide with every world.
    scene = newton.ModelBuilder()
    scene.add_shape_plane((1.0, 0.0, 0.0, 0.4))
    shared_box = scene.add_shape_box(
        -1, xform=wp.transform((0.0, 0.0, 0.7), wp.quat_identity()), hx=0.4, hy=0.4, hz=0.05
    )
    scene.replicate(world, 3)
    model = scene.finalize()
    world_of_shape = model.shape_world.numpy()
    assert sorted(np.unique(world_of_shape)) == [-1, 0, 1, 2]

    pipeline = newton.CollisionPipeline(model, broad_phase="sap")
    state, contacts = model.state(), pipeline.contacts()
    pipeline.collide(state, contacts)
    expected = candidate_pairs(pipeline)

    pipeline.broad_phase = BroadPhaseBVH(model)
    pipeline.collide(state, contacts)
    assert candidate_pairs(pipeline) == expected

    # The pairs cover each world's own shapes and the shared box against every world.
    worlds = {tuple(sorted(world_of_shape[list(pair)])) for pair in expected}
    assert {(0, 0), (1, 1), (2, 2), (-1, 0), (-1, 1), (-1, 2)} <= worlds
    assert {world_of_shape[b] for a, b in expected if a == shared_box} == {0, 1, 2}
    assert len(expected) > 200


@pytest.mark.cuda
@pytest.mark.parametrize("broad_phase", cable_pile.BROAD_PHASES)
def test_cables_settle_into_pile(cuda_device, broad_phase):
    args = cable_pile.Example.create_parser().parse_args(
        ["--num-cables", "12", "--segments", "30", "--broad-phase", broad_phase]
    )
    example = cable_pile.Example(newton.viewer.ViewerNull(), args)
    assert example.graph is not None
    assert isinstance(example.collision_pipeline.broad_phase, BroadPhaseBVH) == (broad_phase == "bvh")
    assert example.model.body_count == 12 * 30
    for _ in range(360):
        example.step()
    example.test_final()

    body_q = example.state_0.body_q.numpy()
    body_qd = example.state_0.body_qd.numpy()
    # Every cable has landed and come to rest in one heap around the drop zone.
    assert body_q[:, 2].max() < 0.5
    assert np.linalg.norm(body_qd[:, :3], axis=1).max() < 0.1
    assert np.linalg.norm(body_q[:, :2], axis=1).max() < 2.0 * example.cable_length
    # Cables stay inextensible through the impact.
    for bodies in example.cable_bodies:
        spacing = np.linalg.norm(np.diff(body_q[bodies, :3], axis=0), axis=1)
        assert spacing.max() < 1.05 * example.cable_length / example.segments

    # Both broad phases find the same candidate pairs in the settled pile.
    model, pipeline = example.model, example.collision_pipeline
    pipeline.collide(example.state_0, example.contacts)
    pairs = candidate_pairs(pipeline)
    assert len(pairs) > 100
    if broad_phase == "bvh":
        pipeline.broad_phase = newton.geometry.BroadPhaseSAP(model.shape_world, shape_flags=model.shape_flags)
    else:
        pipeline.broad_phase = BroadPhaseBVH(model)
    pipeline.collide(example.state_0, example.contacts)
    assert candidate_pairs(pipeline) == pairs


@pytest.mark.cuda
def test_respawn_rebuilds_pile(cuda_device):
    args = cable_pile.Example.create_parser().parse_args(["--num-cables", "3", "--segments", "10"])
    example = cable_pile.Example(newton.viewer.ViewerNull(), args)
    for _ in range(5):
        example.step()
    example.num_cables, example.cable_length, example.segments, example.cable_radius = 5, 0.8, 16, 0.02
    example._respawn_requested = True
    example.step()
    assert example.model.body_count == 5 * 16
    assert example.sim_time == pytest.approx(example.frame_dt)
    assert len(example.cable_bodies) == 5
    # Every segment is a capsule of the new thickness and the same length.
    scale = example.model.shape_scale.numpy()[1:]
    np.testing.assert_allclose(scale[:, 0], 0.02)
    np.testing.assert_allclose(scale[:, 1], 0.5 * 0.8 / 16)
    example.test_final()


@pytest.mark.cuda
def test_thickness_sets_mass_and_stiffness(cuda_device):
    def build(radius):
        args = cable_pile.Example.create_parser().parse_args(
            ["--num-cables", "2", "--segments", "30", "--cable-radius", str(radius)]
        )
        return cable_pile.Example(newton.viewer.ViewerNull(), args).model

    thin, thick = build(0.01), build(0.02)
    # Stretch stiffness scales with the cross-section area and bend stiffness with its square.
    thin_ke, thick_ke = (np.unique(model.joint_target_ke.numpy()) for model in (thin, thick))
    stiffness = thick_ke[thick_ke > 0.0] / thin_ke[thin_ke > 0.0]
    np.testing.assert_allclose(stiffness, [16.0, 4.0], rtol=1.0e-4)
    assert thick.body_mass.numpy().sum() > 3.0 * thin.body_mass.numpy().sum()


@pytest.mark.cuda
def test_air_drag_limits_fall_speed(cuda_device):
    args = cable_pile.Example.create_parser().parse_args(
        ["--num-cables", "1", "--drop-height", "60", "--terminal-velocity", "5"]
    )
    example = cable_pile.Example(newton.viewer.ViewerNull(), args)
    for _ in range(240):
        example.step()
    # Free fall would reach about 39 m/s by now.
    speed = np.linalg.norm(example.state_0.body_qd.numpy()[:, :3], axis=1)
    assert 4.5 < speed.max() < 5.5


@pytest.mark.cuda
def test_maximum_cable_count(cuda_device):
    args = cable_pile.Example.create_parser().parse_args(
        ["--num-cables", str(cable_pile.MAX_NUM_CABLES), "--cable-length", "0.5", "--segments", "8"]
    )
    example = cable_pile.Example(newton.viewer.ViewerNull(), args)
    assert example.model.body_count == cable_pile.MAX_NUM_CABLES * 8
    for _ in range(3):
        example.step()
    example.test_final()

    args.num_cables = cable_pile.MAX_NUM_CABLES + 1
    with pytest.raises(ValueError, match="num_cables"):
        cable_pile.Example(newton.viewer.ViewerNull(), args)


def test_max_tilt_lays_cables_flat():
    layout = cable_pile.create_pile_layout(12, 1.5, 40, max_windings=0.0, max_tilt=0.0)
    ends = np.array([layout.cable_points(i)[[0, -1]] for i in range(12)])
    directions = (ends[:, 1] - ends[:, 0]) / 1.5
    # Straight cables are horizontal and point in different headings.
    np.testing.assert_allclose(directions[:, 2], 0.0, atol=1.0e-9)
    assert np.abs(directions @ directions.T)[np.triu_indices(12, k=1)].min() < 0.5

    tilted = cable_pile.create_pile_layout(12, 1.5, 40, max_windings=0.0, max_tilt=20.0)
    slopes = np.array([np.ptp(tilted.cable_points(i)[[0, -1], 2]) / 1.5 for i in range(12)])
    assert 0.0 < slopes.max() <= np.sin(np.radians(20.0)) + 1.0e-9

    for max_tilt in (-1.0, 91.0):
        with pytest.raises(ValueError, match="max_tilt"):
            cable_pile.create_pile_layout(4, 1.5, 40, max_tilt=max_tilt)


def test_layout_keeps_connectors_clear():
    radius, size = 0.004, (0.06, 0.03, 0.03)
    layout = cable_pile.create_pile_layout(
        40, 0.5, 20, cable_radius=radius, drop_height=0.5, height_range=0.5, connector_size=size
    )
    # Radius of the cylinder that holds a connector at any roll about the cable.
    connector_radius = 0.5 * np.hypot(size[1], size[2])

    def connector_axes(cable):
        points = layout.cable_points(cable)
        steps = np.linspace(0.0, size[0], 13)[:, None]
        ends = [end + steps * (end - near) / np.linalg.norm(end - near) for end, near in (points[:2], points[:-3:-1])]
        return np.concatenate(ends)

    cables = [np.concatenate([sample_cable(layout, i), layout.cable_points(i)[-1:]]) for i in range(40)]
    connectors = [connector_axes(i) for i in range(40)]
    assert min(points[:, 2].min() for points in cables) >= 0.5 + radius - 1.0e-9
    assert min(points[:, 2].min() for points in connectors) >= 0.5 + connector_radius - 1.0e-9

    def distance(a, b):
        return np.linalg.norm(a[:, None] - b[None], axis=2).min()

    for i in range(40):
        for j in range(40):
            if i == j:
                continue
            assert distance(cables[i], cables[j]) > 2.0 * radius
            assert distance(cables[i], connectors[j]) > radius + connector_radius
            assert distance(connectors[i], connectors[j]) > 2.0 * connector_radius

    with pytest.raises(ValueError, match="connector_size"):
        cable_pile.create_pile_layout(4, 1.5, 40, connector_size=(0.1, 0.0, 0.1))


@pytest.mark.cuda
def test_material_contact_and_scene_options(cuda_device):
    options = [
        *("--num-cables", "6", "--cable-length", "0.4", "--cable-radius", "0.003", "--segments", "16"),
        *("--max-windings", "0", "--max-tilt", "0", "--drop-height", "0.4", "--height-range", "0.3"),
        *("--spawn-radius", "0.12", "--terminal-velocity", "0", "--substeps", "20"),
        *("--cable-mass", "0.02", "--stretch-rigidity", "20", "--shear-rigidity", "10"),
        *("--bend-rigidity", "0.01", "--twist-rigidity", "0.005", "--bend-damping-time", "0.05"),
        *("--contact-gap", "0.003", "--friction", "0.5", "--contact-stiffness", "5e4", "--contact-buffer-size", "128"),
        *("--connectors", "--connector-size", "0.04", "0.016", "0.016", "--connector-mass", "0.004"),
        *("--connector-friction", "0.9", "--container-size", "0.8", "--container-height", "0.2"),
        *("--num-worlds", "3"),
    ]
    example = cable_pile.Example(newton.viewer.ViewerNull(), cable_pile.Example.create_parser().parse_args(options))
    model = example.model

    # Every world holds the ground, the five container boxes, and six cables
    # of 16 segments with a connector at each end.
    bodies_per_world = 6 * (16 + 2)
    assert model.body_count == 3 * bodies_per_world
    assert model.shape_count == 3 * (1 + 5 + bodies_per_world)
    assert example.contact_buffer_size == 128

    mass = model.body_mass.numpy()
    for segments, connectors in zip(example.cable_bodies, example.connector_bodies, strict=True):
        assert len(segments) == 16
        assert len(connectors) == 2
        assert mass[segments].sum() == pytest.approx(0.02, rel=1.0e-4)
        np.testing.assert_allclose(mass[connectors], 0.004, rtol=1.0e-4)
    np.testing.assert_array_equal(mass, np.tile(mass[:bodies_per_world], 3))

    # Per-joint stiffness is the section rigidity divided by the segment length.
    stiffness = np.unique(model.joint_target_ke.numpy())
    segment_length = 0.4 / 16
    expected = np.array([0.005, 0.01, 10.0, 20.0]) / segment_length
    np.testing.assert_allclose(stiffness[stiffness > 0.0], expected, rtol=1.0e-4)
    damping = np.unique(model.joint_target_kd.numpy())
    np.testing.assert_allclose(damping[damping > 0.0], 0.05 * expected[:2], rtol=1.0e-4)

    np.testing.assert_allclose(np.unique(model.shape_material_mu.numpy()), [0.5, 0.9], rtol=1.0e-6)
    np.testing.assert_allclose(model.shape_material_ke.numpy(), 5.0e4)
    np.testing.assert_allclose(model.shape_gap.numpy(), 0.003)

    for _ in range(180):
        example.step()
    example.test_final()

    body_q = example.state_0.body_q.numpy().reshape(3, bodies_per_world, 7)
    # The pile lands inside the container, on its floor, in every world.
    assert np.abs(body_q[:, :, :2]).max() < 0.4
    assert body_q[:, :, 2].min() > cable_pile.CONTAINER_THICKNESS
    assert body_q[:, :, 2].max() < cable_pile.CONTAINER_THICKNESS + 0.2
    # Connectors stay welded to the cable ends.
    for segments, connectors in zip(example.cable_bodies, example.connector_bodies, strict=True):
        gaps = np.linalg.norm(body_q[0, connectors, :3] - body_q[0, [segments[0], segments[-1]], :3], axis=1)
        np.testing.assert_allclose(gaps, 0.5 * (0.04 + segment_length), rtol=0.05)


@pytest.mark.cuda
@pytest.mark.parametrize(("shape", "wall_shapes"), [("cup", 48), ("bowl", 9 * 48)])
def test_round_container_holds_pile(cuda_device, shape, wall_shapes):
    options = [
        *("--num-cables", "6", "--cable-length", "0.3", "--cable-radius", "0.004", "--segments", "16"),
        *("--max-windings", "0", "--drop-height", "0.4", "--height-range", "0.2", "--spawn-radius", "0.05"),
        *("--container-size", "0.6", "--container-shape", shape, "--container-thickness", "0.01"),
    ]
    example = cable_pile.Example(newton.viewer.ViewerNull(), cable_pile.Example.create_parser().parse_args(options))
    # The ground, the container floor and wall panels, and six cables of 16 segments.
    assert example.model.shape_count == 1 + 1 + wall_shapes + 6 * 16

    for _ in range(180):
        example.step()
    example.test_final()

    # The pile lands inside the container, above its floor and below its rim.
    body_q = example.state_0.body_q.numpy()
    assert np.linalg.norm(body_q[:, :2], axis=1).max() < 0.3
    assert body_q[:, 2].min() > 0.01
    assert body_q[:, 2].max() < 0.01 + 0.3


@pytest.mark.cuda
def test_invalid_example_options(cuda_device):
    parser = cable_pile.Example.create_parser()
    for options, message in [
        (["--cable-mass", "0"], "cable_mass"),
        (["--bend-rigidity", "-1"], "bend_rigidity"),
        (["--friction", "-0.1"], "friction"),
        (["--num-worlds", "0"], "num_worlds"),
        (["--container-size", "1", "--drop-height", "0.01"], "drop_height"),
        (["--container-thickness", "0"], "container_thickness"),
        (["--container-size", "1", "--container-shape", "bowl", "--container-height", "0.6"], "container_height"),
    ]:
        with pytest.raises(ValueError, match=message):
            cable_pile.Example(newton.viewer.ViewerNull(), parser.parse_args(options))


def test_stacked_layout_forms_polygon_layers():
    radius = 0.01
    layout = cable_pile.create_pile_layout(
        9, 1.0, 20, cable_radius=radius, max_windings=0.0, drop_height=0.5, height_range=0.8, spawn_radius=0.2,
        layout="stacked", stack_sides=6,
    )  # fmt: skip
    cables = [layout.cable_points(i) for i in range(9)]
    directions = np.array([(p[-1] - p[0]) / 1.0 for p in cables])
    centers = np.array([p.mean(axis=0) for p in cables])
    # Cables lie flat, two per layer, with the last layer holding the odd one.
    np.testing.assert_allclose(directions[:, 2], 0.0, atol=1.0e-9)
    np.testing.assert_allclose(centers[0::2][:4, 2], centers[1::2, 2])
    # Layers start at the drop height and are spread evenly over the height range.
    heights = centers[0::2, 2]
    np.testing.assert_allclose(heights, 0.5 + radius + 0.2 * np.arange(5))
    for layer in range(4):
        a, b = 2 * layer, 2 * layer + 1
        # The pair is parallel, on opposite sides of the center, and each layer
        # is turned by one side of the hexagon.
        np.testing.assert_allclose(directions[a], directions[b], atol=1.0e-9)
        np.testing.assert_allclose(centers[a, :2], -centers[b, :2], atol=1.0e-9)
        assert np.linalg.norm(centers[a, :2]) == pytest.approx(0.2)
        assert centers[a, :2] @ directions[a, :2] == pytest.approx(0.0, abs=1.0e-9)
        heading = np.radians(60.0 * layer)
        np.testing.assert_allclose(directions[a, :2], [np.cos(heading), np.sin(heading)], atol=1.0e-9)

    # The poses do not depend on the seed.
    other = cable_pile.create_pile_layout(
        9, 1.0, 20, cable_radius=radius, max_windings=0.0, drop_height=0.5, height_range=0.8, spawn_radius=0.2,
        layout="stacked", stack_sides=6, seed=5,
    )  # fmt: skip
    np.testing.assert_allclose(other.positions, layout.positions)

    for kwargs, message in [({"layout": "spiral"}, "layout"), ({"layout": "stacked", "stack_sides": 2}, "stack_sides")]:
        with pytest.raises(ValueError, match=message):
            cable_pile.create_pile_layout(4, 1.0, 20, **kwargs)


@pytest.mark.parametrize("connector_size", [None, (0.08, 0.03, 0.04)])
def test_stacked_layout_starts_without_overlap(connector_size):
    radius = 0.006
    # A short height range and a small polygon: layers and pairs are packed as
    # closely as coiled cables and their connectors allow.
    layout = cable_pile.create_pile_layout(
        15, 0.8, 30, cable_radius=radius, max_windings=4.0, drop_height=0.3, height_range=0.01, spawn_radius=0.0,
        connector_size=connector_size, layout="stacked",
    )  # fmt: skip
    clearance = radius if connector_size is None else 0.5 * np.hypot(*connector_size[1:])

    def envelope(cable):
        points = layout.cable_points(cable)
        samples = [sample_cable(layout, cable), points[-1:]]
        if connector_size is not None:
            steps = np.linspace(0.0, connector_size[0], 9)[:, None]
            samples += [
                end + steps * (end - near) / np.linalg.norm(end - near) for end, near in (points[:2], points[:-3:-1])
            ]
        return np.concatenate(samples)

    clouds = [envelope(i) for i in range(15)]
    assert min(points[:, 2].min() for points in clouds) >= 0.3 + radius - 1.0e-9
    for i in range(15):
        for j in range(i + 1, 15):
            distance = np.linalg.norm(clouds[i][:, None] - clouds[j][None], axis=2).min()
            # Connector axes of different cables are checked against the cable
            # radius here; the layer spacing keeps whole connectors apart.
            assert distance > 2.0 * radius
            if i // 2 != j // 2:
                gap = clouds[max(i, j)][:, 2].min() - clouds[min(i, j)][:, 2].max()
                assert gap > 2.0 * clearance - 1.0e-9
    # Packed layers stay compact.
    assert layout.top < 0.3 + 8 * (0.8 / 3.0)


@pytest.mark.cuda
def test_stacked_cables_settle(cuda_device):
    options = [
        *("--layout", "stacked", "--stack-sides", "8", "--num-cables", "10", "--cable-length", "0.6"),
        *("--segments", "20", "--max-windings", "0", "--drop-height", "0.2", "--height-range", "0.4"),
        *("--connectors", "--container-size", "1.0"),
    ]
    example = cable_pile.Example(newton.viewer.ViewerNull(), cable_pile.Example.create_parser().parse_args(options))
    for _ in range(240):
        example.step()
    example.test_final()
    body_q = example.state_0.body_q.numpy()
    body_qd = example.state_0.body_qd.numpy()
    assert np.abs(body_q[:, :2]).max() < 0.5
    # Connectors keep the layers from lying flat on each other.
    assert body_q[:, 2].max() < 0.35
    assert np.linalg.norm(body_qd[:, :3], axis=1).max() < 0.2


@pytest.mark.cuda
def test_respawn_restores_side_panel(cuda_device):
    class PanelViewer(newton.viewer.ViewerNull):
        """Viewer that drops its side-panel callbacks with the model, like the GL viewer."""

        def clear_model(self):
            super().clear_model()
            self.side_panel = []

        def register_ui_callback(self, callback, position="side"):
            self.side_panel.append(callback)

    args = cable_pile.Example.create_parser().parse_args(["--num-cables", "2", "--segments", "8"])
    example = cable_pile.Example(PanelViewer(), args)
    example.viewer.register_ui_callback(example.gui)
    for _ in range(2):
        example._respawn_requested = True
        example.step()
        assert example.viewer.side_panel == [example.gui]
