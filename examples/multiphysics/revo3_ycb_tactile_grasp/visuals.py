# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Draw a GraspSession without adding its visual meshes to the physics model."""

import newton.viewer
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .dynamics import FINGERS

# RGB, roughness, metallic. The upstream link archive contains triangle soup
# without material bindings; distinguish metal housings from the rubber pads.
_SILVER = (0.65, 0.70, 0.75), 0.43, 0.30
_RUBBER = (0.17, 0.21, 0.25), 0.82, 0.0
_LED = (0.12, 0.69, 0.82), 0.28, 0.1
_GEL = (0.98, 0.59, 0.23)
_SCAN = (1.0, 1.0, 1.0), 0.57, 0.0
# Match the Cat's Cradle preview palette. These are display primitives only.
_PROXY_FINGER = (0.64, 0.69, 0.74)
_PROXY_PALM = (0.25, 0.31, 0.38)
# MCP, PIP, DIP: axial center offset, radius, cylinder half-height in meters.
# A shorter distal shell exposes the independently measured pad center.
_FINGER_CAPSULES = ((0.023, 0.010, 0.014), (0.015, 0.009, 0.008), (0.002, 0.007, 0.003))
_THUMB_CAPSULES = ((0.021, 0.011, 0.011), (0.016, 0.010, 0.009), (0.002, 0.007, 0.003))


@wp.kernel
def _surface_points(points: wp.array[wp.vec3d], used: wp.array[int], surface: wp.array[wp.vec3]):
    i = wp.tid()
    surface[i] = wp.vec3(points[used[i]])


@wp.kernel
def _pad_centers(points: wp.array[wp.vec3d], ranges: wp.array[wp.vec2i], centers: wp.array[wp.vec3]):
    finger = wp.tid()
    start, stop = ranges[finger][0], ranges[finger][1]
    center = wp.vec3d(0.0)
    for node in range(start, stop):
        center += points[node]
    centers[finger] = wp.vec3(center / wp.float64(stop - start))


def _appearance(name):
    # "tubber" is the spelling of the ring PIP rubber link in the source.
    if any(token in name for token in ("rubber", "tubber", "touch")):
        return _RUBBER
    return _LED if "led" in name else _SILVER


class Visuals:
    """Log immutable rigid prototypes, FK instance poses, and world-space FEM surfaces."""

    def __init__(self, viewer, session, device, *, proxy_hand=False):
        self.viewer = viewer
        self.session = session
        self.device = device
        self.proxy_hand = proxy_hand
        self.parts = []
        self._first = True

    def _array(self, data, dtype):
        return wp.array(np.ascontiguousarray(data), dtype=dtype, device=self.device)

    def _prototype(self, name, points, faces, pose, appearance, *, normals=None, uvs=None, texture=None):
        # A quaternion cannot encode a negative determinant. Bake a fixed local
        # reflection into the prototype and reverse winding, leaving a proper
        # rotation for the instance. Rigid joint motion preserves handedness.
        sign = -1.0 if np.linalg.det(pose[:3, :3]) < 0.0 else 1.0
        if sign < 0:
            points = points * [-1, 1, 1]
            faces = faces[:, ::-1]
            if normals is not None:
                normals = normals * [-1, 1, 1]
        color, roughness, metallic = appearance
        self.viewer.log_mesh(
            f"/geometry/{name}",
            self._array(points, wp.vec3),
            self._array(faces.ravel(), wp.int32),
            normals=None if normals is None else self._array(normals, wp.vec3),
            uvs=None if uvs is None else self._array(uvs, wp.vec2),
            texture=texture,
            hidden=True,
            color=color,
            roughness=roughness,
            metallic=metallic,
        )
        return sign

    def _instance(self, path, name, transform, appearance, textured=False):
        # The GL shader reads its texture enable bit from the *instance*
        # material; a texture on the mesh alone does not turn on sampling.
        color, roughness, metallic = appearance
        self.viewer.log_instances(
            path,
            f"/geometry/{name}",
            transform,
            None,
            self._array([color], wp.vec3) if self._first else None,
            self._array([[roughness, metallic, 0.0, float(textured)]], wp.vec4) if self._first else None,
        )

    def _transforms(self, poses):
        poses = np.asarray(poses)
        xyzw = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
        return self._array(np.column_stack((poses[:, :3, 3], xyzw)), wp.transform)

    def _initialize_hand(self, poses):
        from revo3_grasp.paths import HAND

        with np.load(HAND / "links.npz") as links:
            for name in poses:
                if f"verts/{name}" not in links or "DIP_rubber" in name:
                    continue
                # Weld duplicate triangle corners for smooth shading and much
                # smaller prototypes; no geometry is decimated.
                points, inverse = np.unique(links[f"verts/{name}"], axis=0, return_inverse=True)
                faces = inverse.reshape(-1)[links[f"faces/{name}"]]
                appearance = _appearance(name)
                sign = self._prototype(name, points, faces, poses[name], appearance)
                self.parts.append((name, np.diag([sign, 1, 1, 1]), f"/hand/{name}", name, appearance))

        self.gels = {}
        node_ids = []
        for finger in self.session.ranges:
            used, faces = self.session.gel_surface(finger)
            rows = slice(len(node_ids), len(node_ids) + len(used))
            node_ids.extend(used)
            self.gels[finger] = rows, self._array(faces.ravel(), wp.int32)
        self.surface_nodes = self._array(node_ids, wp.int32)
        self.surface = wp.empty(len(node_ids), dtype=wp.vec3, device=self.device)

    def _initialize(self, poses):
        import trimesh
        from revo3_grasp.paths import YCB

        folder = YCB / self.session.object_id
        mesh = trimesh.load_mesh(folder / "textured.obj", process=False)
        pose = self.session.object_to_world
        name = f"ycb_{self.session.object_id}"  # USD identifiers cannot start with a digit
        sign = self._prototype(
            name,
            mesh.vertices,
            mesh.faces,
            pose,
            _SCAN,
            normals=mesh.vertex_normals,
            uvs=mesh.visual.uv,
            texture=str((folder / "texture_map.png").resolve()),
        )
        # All six upstream grasps hold the object at a prescribed, fixed pose.
        self._instance(
            f"/object/{name}", name, self._transforms([pose @ np.diag([sign, 1, 1, 1])]), _SCAN, textured=True
        )

        if self.proxy_hand:
            self._initialize_proxy()
        else:
            self._initialize_hand(poses)
        self._set_camera()

    def _initialize_proxy(self):
        # Register geometry once; a frame only updates link transforms and pad centers.
        for fingers, segments in ((("thumb",), _THUMB_CAPSULES), (FINGERS[1:], _FINGER_CAPSULES)):
            thumb = fingers == ("thumb",)
            for joint, (offset, radius, half_height) in zip(("MCP", "PIP", "DIP"), segments, strict=True):
                name = f"{'thumb' if thumb else 'finger'}_{joint}"
                self.viewer.log_geo(
                    f"/geometry/{name}", newton.GeoType.CAPSULE, (radius, half_height), 0, True, hidden=True
                )
                local = np.eye(4)
                if thumb:
                    local[:3, :3] = Rotation.from_euler("x", -90, degrees=True).as_matrix()
                local[1 if thumb else 2, 3] = offset
                for finger in fingers:
                    self.parts.append(
                        (
                            f"right_{finger}_{joint}_link",
                            local,
                            f"/proxy/{finger}/{joint}",
                            name,
                            (_PROXY_FINGER, 0.5, 0.0),
                        )
                    )
        palm = np.eye(4)
        palm[2, 3] = 0.058
        self.viewer.log_geo("/geometry/palm", newton.GeoType.BOX, (0.013, 0.039, 0.039), 0, True, hidden=True)
        self.parts.append(("right_hand_base_link", palm, "/proxy/palm", "palm", (_PROXY_PALM, 0.5, 0.0)))
        self.pad_ranges = self._array(
            [(self.session.ranges[f].start, self.session.ranges[f].stop) for f in FINGERS], wp.vec2i
        )
        self.pads = wp.empty(len(FINGERS), dtype=wp.vec3, device=self.device)
        self.pad_colors = self._array([_GEL] * len(FINGERS), wp.vec3)

    def _render_pad_centers(self):
        wp.launch(
            _pad_centers,
            len(FINGERS),
            inputs=[self.session.hand.state.particle_q, self.pad_ranges],
            outputs=[self.pads],
            device=self.device,
        )
        self.viewer.log_points("/proxy/pads", self.pads, radii=0.0115, colors=self.pad_colors)

    def _set_camera(self):
        # Look across the palm from the thumb side. All six scans and the
        # full open-hand trajectory fit at this scale (world coordinates in m).
        target = np.array([0.044, 0.0, 0.118])
        eye = target + np.array([0.176, 0.220, 0.150])
        front = target - eye
        pitch = np.degrees(np.arctan2(front[2], np.hypot(*front[:2])))
        yaw = np.degrees(np.arctan2(front[1], front[0]))
        self.viewer.set_camera(wp.vec3(*eye), pitch=float(pitch), yaw=float(yaw))
        self.viewer.camera_speed = 0.15
        if isinstance(self.viewer, newton.viewer.ViewerGL):
            self.viewer.camera.set_pivot(target)
            # The default 10 m shadow frustum barely resolves a fingertip.
            self.viewer.renderer.shadow_extents = 0.32
            self.viewer.renderer.exposure = 1.08
            self.viewer.renderer.sky_upper = (0.16, 0.25, 0.33)
            self.viewer.renderer.sky_lower = (0.09, 0.12, 0.16)

        # ViewerUSD.set_camera is a no-op; give the exported animation a
        # selectable camera with the same framing as the interactive viewer.
        if type(self.viewer) is newton.viewer.ViewerUSD:
            from pxr import Gf, UsdGeom

            camera = UsdGeom.Camera.Define(self.viewer.stage, self.viewer.root.GetPath().AppendChild("GraspView"))
            camera.CreateVerticalApertureAttr(24.0)
            camera.CreateHorizontalApertureAttr(32.0)
            camera.CreateFocalLengthAttr(float(12.0 / np.tan(np.radians(22.5))))
            camera.CreateClippingRangeAttr(Gf.Vec2f(0.002, 10.0))
            view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
            camera.AddTransformOp().Set(view.GetInverse())

    def render(self):
        """Publish this accepted session snapshot inside the caller's open frame."""
        if isinstance(self.viewer, newton.viewer.ViewerNull):
            return
        poses = self.session.link_poses()
        if self._first:
            self._initialize(poses)
        transforms = self._transforms([poses[link] @ local for link, local, *_ in self.parts])
        for i, (_, _, path, name, appearance) in enumerate(self.parts):
            self._instance(path, name, transforms[i : i + 1], appearance)
        self._first = False
        if self.proxy_hand:
            self._render_pad_centers()
            return
        wp.launch(
            _surface_points,
            len(self.surface),
            inputs=[self.session.hand.state.particle_q, self.surface_nodes],
            outputs=[self.surface],
            device=self.device,
        )
        for finger, (rows, indices) in self.gels.items():
            self.viewer.log_mesh(
                f"/gels/{finger}",
                self.surface[rows],
                indices,
                color=_GEL,
                roughness=0.43,
                backface_culling=False,
            )
