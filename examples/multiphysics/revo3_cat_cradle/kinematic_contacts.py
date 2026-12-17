# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Present prescribed moving surfaces as world-space contacts to particle-only XPBD."""

from copy import copy

import warp as wp


@wp.kernel
def _to_world(
    count: wp.array[int],
    shape: wp.array[int],
    owner: wp.array[int],
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    local_pos: wp.array[wp.vec3],
    local_vel: wp.array[wp.vec3],
    world_pos: wp.array[wp.vec3],
    world_vel: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= count[0]:
        return
    body = owner[shape[i]]
    p = local_pos[i]
    v = local_vel[i]
    if body >= 0:
        xf = pose[body]
        qd = twist[body]
        p = wp.transform_point(xf, p)
        arm = p - wp.transform_point(xf, com[body])
        v = wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), arm) + wp.transform_vector(xf, v)
    world_pos[i] = p
    world_vel[i] = v


class WorldContacts:
    def __init__(self, local):
        self.local = local
        # The collision pipeline owns the count, IDs, world normals and ordering.
        # Only the two body-local fields need separate solver-side storage.
        self.world = copy(local)
        self.world.soft_contact_body_pos = wp.empty_like(local.soft_contact_body_pos)
        self.world.soft_contact_body_vel = wp.empty_like(local.soft_contact_body_vel)

    def update(self, model, state):
        local, world = self.local, self.world
        wp.launch(
            _to_world,
            dim=local.soft_contact_max,
            inputs=[
                local.soft_contact_count,
                local.soft_contact_shape,
                model.shape_body,
                state.body_q,
                state.body_qd,
                model.body_com,
                local.soft_contact_body_pos,
                local.soft_contact_body_vel,
            ],
            outputs=[world.soft_contact_body_pos, world.soft_contact_body_vel],
            device=model.device,
        )
        return world
