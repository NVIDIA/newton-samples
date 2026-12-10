# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounding volume hierarchy (BVH) broad phase for :class:`newton.CollisionPipeline`.

Sweep and prune sorts shapes along one axis and tests every pair whose
intervals overlap on it. In a dense pile most of those pairs are far apart on
the other two axes, so the sweep tests hundreds of pairs for each pair it
keeps. A BVH query visits only the shapes near each bounding box, which is
faster once a pile holds tens of thousands of segments.

The tree is a :class:`warp.Bvh` that is rebuilt from the current bounding boxes
on every launch, so it runs inside a CUDA graph.
"""

from __future__ import annotations

import newton
import numpy as np
import warp as wp
from newton.geometry import BroadPhaseSAP

_BODY_FLAG_KINEMATIC = wp.constant(int(newton.BodyFlags.KINEMATIC))


@wp.func
def _groups_collide(group_a: int, group_b: int) -> bool:
    """Newton's collision-group rule: positive groups collide with themselves and with negative groups."""
    if group_a == 0 or group_b == 0:
        return False
    if group_a > 0:
        return group_a == group_b or group_b < 0
    return group_a != group_b


@wp.func
def _is_excluded(pair: wp.vec2i, filter_pairs: wp.array[wp.vec2i], num_filter_pairs: int) -> bool:
    """Binary search for ``pair`` in the lexicographically sorted excluded pairs."""
    low = wp.int32(0)
    high = num_filter_pairs - 1
    while low <= high:
        mid = (low + high) >> 1
        other = filter_pairs[mid]
        if pair[0] == other[0] and pair[1] == other[1]:
            return True
        if pair[0] < other[0] or (pair[0] == other[0] and pair[1] < other[1]):
            high = mid - 1
        else:
            low = mid + 1
    return False


@wp.func
def _test_and_write_pair(
    shape_a: int,
    shape_b: int,
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
    shape_collision_group: wp.array[int],
    shape_world: wp.array[int],
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    filter_pairs: wp.array[wp.vec2i],
    num_filter_pairs: int,
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],
):
    """Append the pair if it passes the same tests as Newton's built-in broad phases."""
    lower_a = shape_lower[shape_a]
    upper_a = shape_upper[shape_a]
    lower_b = shape_lower[shape_b]
    upper_b = shape_upper[shape_b]
    if (
        lower_a[0] > upper_b[0]
        or upper_a[0] < lower_b[0]
        or lower_a[1] > upper_b[1]
        or upper_a[1] < lower_b[1]
        or lower_a[2] > upper_b[2]
        or upper_a[2] < lower_b[2]
    ):
        return

    # Shapes collide within a world; a shape of world -1 collides with every world.
    world_a = shape_world[shape_a]
    world_b = shape_world[shape_b]
    if world_a != -1 and world_b != -1 and world_a != world_b:
        return
    if not _groups_collide(shape_collision_group[shape_a], shape_collision_group[shape_b]):
        return

    if shape_body.shape[0] > 0:
        body_a = shape_body[shape_a]
        body_b = shape_body[shape_b]
        if body_a >= 0 and body_a == body_b:
            return
        if body_a < 0 and body_b < 0:
            return
        if not include_static_kinematic_pairs and body_flags.shape[0] > 0:
            immovable_a = body_a < 0
            immovable_b = body_b < 0
            if not immovable_a:
                immovable_a = (body_flags[body_a] & _BODY_FLAG_KINEMATIC) != 0
            if not immovable_b:
                immovable_b = (body_flags[body_b] & _BODY_FLAG_KINEMATIC) != 0
            if immovable_a and immovable_b:
                return

    pair = wp.vec2i(wp.min(shape_a, shape_b), wp.max(shape_a, shape_b))
    if _is_excluded(pair, filter_pairs, num_filter_pairs):
        return

    index = wp.atomic_add(candidate_pair_count, 0, 1)
    if index < candidate_pair.shape[0]:
        candidate_pair[index] = pair


@wp.kernel(enable_backward=False)
def _copy_tree_bounds(
    tree_shape: wp.array[int],
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
    tree_lower: wp.array[wp.vec3],
    tree_upper: wp.array[wp.vec3],
):
    item = wp.tid()
    shape = tree_shape[item]
    tree_lower[item] = shape_lower[shape]
    tree_upper[item] = shape_upper[shape]


@wp.kernel(enable_backward=False)
def _find_pairs(
    bvh_id: wp.uint64,
    tree_shape: wp.array[int],
    plane_shape: wp.array[int],
    # Tree group of the shapes of world -1, or -1 if the tree holds none.
    shared_group: int,
    shape_lower: wp.array[wp.vec3],
    shape_upper: wp.array[wp.vec3],
    shape_collision_group: wp.array[int],
    shape_world: wp.array[int],
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    filter_pairs: wp.array[wp.vec2i],
    num_filter_pairs: int,
    candidate_pair: wp.array[wp.vec2i],
    candidate_pair_count: wp.array[int],
):
    tid = wp.tid()
    tree_count = tree_shape.shape[0]

    if tid >= tree_count:
        # A plane against the planes after it. Planes against other shapes are found below.
        plane = tid - tree_count
        for other in range(plane + 1, plane_shape.shape[0]):
            _test_and_write_pair(
                plane_shape[plane],
                plane_shape[other],
                shape_lower,
                shape_upper,
                shape_collision_group,
                shape_world,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                filter_pairs,
                num_filter_pairs,
                candidate_pair,
                candidate_pair_count,
            )
        return

    shape = tree_shape[tid]
    lower = shape_lower[shape]
    upper = shape_upper[shape]
    world = shape_world[shape]
    item = wp.int32(0)

    # Shapes of the same world. Both shapes of a pair find each other, so the lower index writes it.
    group = world
    if world < 0:
        group = shared_group
    query = wp.bvh_query_aabb(bvh_id, lower, upper, wp.bvh_get_group_root(bvh_id, group))
    while wp.bvh_query_next(query, item):
        if item > tid:
            _test_and_write_pair(
                shape,
                tree_shape[item],
                shape_lower,
                shape_upper,
                shape_collision_group,
                shape_world,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                filter_pairs,
                num_filter_pairs,
                candidate_pair,
                candidate_pair_count,
            )

    # Shapes of world -1 do not search the other worlds, so each world's shapes find them.
    if world >= 0 and shared_group >= 0:
        shared_query = wp.bvh_query_aabb(bvh_id, lower, upper, wp.bvh_get_group_root(bvh_id, shared_group))
        while wp.bvh_query_next(shared_query, item):
            _test_and_write_pair(
                shape,
                tree_shape[item],
                shape_lower,
                shape_upper,
                shape_collision_group,
                shape_world,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                filter_pairs,
                num_filter_pairs,
                candidate_pair,
                candidate_pair_count,
            )

    for plane in range(plane_shape.shape[0]):
        _test_and_write_pair(
            shape,
            plane_shape[plane],
            shape_lower,
            shape_upper,
            shape_collision_group,
            shape_world,
            shape_body,
            body_flags,
            include_static_kinematic_pairs,
            filter_pairs,
            num_filter_pairs,
            candidate_pair,
            candidate_pair_count,
        )


class BroadPhaseBVH(BroadPhaseSAP):
    """Find shape pairs with overlapping bounding boxes by querying a BVH of the shapes.

    :class:`newton.CollisionPipeline` only runs its own broad-phase classes, and
    picks the call by type. This class therefore derives from
    :class:`newton.geometry.BroadPhaseSAP` and replaces :meth:`launch`, which
    returns the same pairs. It uses none of the base class's state, so it does
    not call the base constructor. Install it on a pipeline built with
    ``broad_phase="sap"``::

        pipeline = newton.CollisionPipeline(model, broad_phase="sap")
        pipeline.broad_phase = BroadPhaseBVH(model)

    Each world's shapes form one group of the tree, so a query never visits
    another world. Planes stay out of the tree, because a bounding box that
    spans kilometers leaves the tree no resolution for the shapes inside it;
    every shape is tested against every plane instead.

    Speculative contacts are not supported.

    Args:
        model: The model whose shapes collide.
    """

    def __init__(self, model: newton.Model):
        device = model.device
        flags = model.shape_flags.numpy()
        world = model.shape_world.numpy()
        is_plane = model.shape_type.numpy() == int(newton.GeoType.PLANE)
        collides = (flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0

        tree_shape = np.flatnonzero(collides & ~is_plane).astype(np.int32)
        plane_shape = np.flatnonzero(collides & is_plane).astype(np.int32)
        self.tree_shape = wp.array(tree_shape, dtype=wp.int32, device=device)
        self.plane_shape = wp.array(plane_shape, dtype=wp.int32, device=device)

        # Shapes of world -1 form a group of their own after the last world.
        tree_world = world[tree_shape]
        shared = tree_world < 0
        shared_group = int(tree_world.max(initial=-1)) + 1
        self.shared_group = shared_group if shared.any() else -1

        self.bvh = None
        if len(tree_shape):
            # The tree is rebuilt before it is first queried, so its first bounds only
            # have to be valid: unit boxes in a row.
            lower = np.zeros((len(tree_shape), 3), dtype=np.float32)
            lower[:, 0] = 2.0 * np.arange(len(tree_shape))
            self.tree_lower = wp.array(lower, dtype=wp.vec3, device=device)
            self.tree_upper = wp.array(lower + 1.0, dtype=wp.vec3, device=device)
            self.tree_group = wp.array(np.where(shared, shared_group, tree_world), dtype=wp.int32, device=device)
            self.bvh = wp.Bvh(self.tree_lower, self.tree_upper, groups=self.tree_group)

    def launch(
        self,
        shape_lower: wp.array[wp.vec3],
        shape_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float] | None,
        shape_collision_group: wp.array[int],
        shape_world: wp.array[int],
        shape_count: int,
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        device=None,
        filter_pairs: wp.array[wp.vec2i] | None = None,
        num_filter_pairs: int | None = None,
        skip_count_zero: bool = False,
        *,
        shape_body: wp.array[int] | None = None,
        body_flags: wp.array[int] | None = None,
        include_static_kinematic_pairs: bool = True,
        shape_displacement: wp.array[wp.vec3] | None = None,
        sort_axis_displacement_limit: float | None = None,
    ) -> None:
        """Write the candidate shape pairs; see :meth:`newton.geometry.BroadPhaseSAP.launch`.

        ``shape_lower`` and ``shape_upper`` must already include the contact
        gaps, as they do when :class:`newton.CollisionPipeline` makes the call.
        """
        if shape_gap is not None:
            raise NotImplementedError("BroadPhaseBVH expects bounding boxes that already include the contact gaps")
        if shape_displacement is not None:
            raise NotImplementedError("BroadPhaseBVH does not support speculative contacts")

        if device is None:
            device = shape_lower.device
        if not skip_count_zero:
            candidate_pair_count.zero_()
        if shape_body is None:
            shape_body = wp.empty(0, dtype=wp.int32, device=device)
        if body_flags is None:
            body_flags = wp.empty(0, dtype=wp.int32, device=device)
        if filter_pairs is None or filter_pairs.shape[0] == 0:
            filter_pairs = wp.empty(0, dtype=wp.vec2i, device=device)
            num_filter_pairs = 0
        elif num_filter_pairs is None:
            num_filter_pairs = filter_pairs.shape[0]

        bvh_id = wp.uint64(0)
        if self.bvh is not None:
            wp.launch(
                _copy_tree_bounds,
                dim=self.tree_shape.shape[0],
                inputs=[self.tree_shape, shape_lower, shape_upper],
                outputs=[self.tree_lower, self.tree_upper],
                device=device,
                record_tape=False,
            )
            # Shapes move far between the release and the pile, so refitting the old tree is not enough.
            self.bvh.rebuild()
            bvh_id = self.bvh.id

        wp.launch(
            _find_pairs,
            dim=self.tree_shape.shape[0] + self.plane_shape.shape[0],
            inputs=[
                bvh_id,
                self.tree_shape,
                self.plane_shape,
                self.shared_group,
                shape_lower,
                shape_upper,
                shape_collision_group,
                shape_world,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                filter_pairs,
                num_filter_pairs,
            ],
            outputs=[candidate_pair, candidate_pair_count],
            device=device,
            record_tape=False,
        )
