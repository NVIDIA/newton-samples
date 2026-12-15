# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Draw a GraspSession without adding its visual meshes to the physics model."""

import newton.viewer
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from . import dynamics

# RGB, roughness, metallic. The upstream link archive contains triangle soup
# without material bindings; distinguish metal housings from the rubber pads.
_SILVER = (0.65, 0.70, 0.75), 0.43, 0.30
_RUBBER = (0.17, 0.21, 0.25), 0.82, 0.0
_LED = (0.12, 0.69, 0.82), 0.28, 0.1
_GEL = (0.98, 0.59, 0.23)
_SCAN = (1.0, 1.0, 1.0), 0.57, 0.0


def _normals(points, faces):
    """Area-weighted normals, recomputed on the actual deformed gel geometry."""
    a, b, c = points[faces].transpose(1, 0, 2)
    area = np.cross(b - a, c - a)
    normals = np.zeros_like(points)
    for column in faces.T:
        np.add.at(normals, column, area)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-20)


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
        self._first = True

    def _array(self, data, dtype):
        return wp.array(np.ascontiguousarray(data), dtype=dtype, device=self.device)

    def _mesh(self, path, points, indices, normals, **kwargs):
        self.viewer.log_mesh(
            path,
            self._array(points, wp.vec3),
            indices,
            normals=self._array(normals, wp.vec3),
            **kwargs,
        )
        if self._first and type(self.viewer) is newton.viewer.ViewerUSD:
            from pxr import UsdGeom

            # Older ViewerUSD writers leave the USD default (Catmull-Clark).
            # These are the final scan/FEM triangles, not subdivision cages.
            mesh_path = self.viewer.root.GetPath().AppendPath((self.viewer.layer.name_prefix + path).lstrip("/"))
            UsdGeom.Mesh.Get(self.viewer.stage, mesh_path).CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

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
        self._mesh(
            f"/geometry/{name}",
            points,
            self._array(faces.ravel(), wp.int32),
            _normals(points, faces) if normals is None else normals,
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

    def _transforms(self, poses, signs):
        poses = np.asarray(poses)
        rotations = poses[:, :3, :3].copy()
        rotations[:, :, 0] *= np.asarray(signs)[:, None]
        xyzw = Rotation.from_matrix(rotations).as_quat()
        return self._array(np.column_stack((poses[:, :3, 3], xyzw)), wp.transform)

    def _initialize_hand(self, poses):
        from revo3_grasp.paths import HAND
        from revo3_grasp.synergy import FINGERS

        self.links = {}
        with np.load(HAND / "links.npz") as links:
            for name in poses:
                if f"verts/{name}" not in links or "DIP_rubber" in name:
                    continue
                # Weld duplicate triangle corners for smooth shading and much
                # smaller prototypes; no geometry is decimated.
                points, inverse = np.unique(links[f"verts/{name}"], axis=0, return_inverse=True)
                faces = inverse.reshape(-1)[links[f"faces/{name}"]]
                self.links[name] = self._prototype(name, points, faces, poses[name], _appearance(name))

        self.gels = {}
        for finger in FINGERS:
            used, faces = self.session.gel_surface(finger)
            self.gels[finger] = used, faces, self._array(faces.ravel(), wp.int32)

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
        self._instance(f"/object/{name}", name, self._transforms([pose], [sign]), _SCAN, textured=True)

        if self.proxy_hand:
            self.viewer.log_geo("/geometry/bone", newton.GeoType.CYLINDER, (1.0, 1.0), 0.0, True, hidden=True)
        else:
            self._initialize_hand(poses)
        self._set_camera()

    def _render_proxy_hand(self, poses):
        # Only joint origins and one centroid per simulated pad enter the drawing.
        # The primitives are display glyphs, not collision shapes or FEM surfaces.
        joints, pads, bones, scales = [], [], [], []
        for finger in dynamics.FINGERS:
            base = "CMP" if finger == "thumb" else "MPR"
            chain = [poses[f"right_{finger}_{joint}_link"][:3, 3] for joint in (base, "MCP", "PIP", "DIP")]
            pad = self.session.positions[self.session.ranges[finger]].mean(axis=0)
            joints.extend(chain)
            pads.append(pad)
            for a, b in zip(chain, [*chain[1:], pad], strict=True):
                direction = b - a
                length = np.linalg.norm(direction)
                if length > 1e-8:
                    rot = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(*(direction / length)))
                    bones.append(wp.transform((a + b) * 0.5, rot))
                    scales.append((0.0065, 0.0065, length * 0.5))
        palm = poses["right_palm"]
        self.viewer.log_shapes(
            "/proxy/palm",
            newton.GeoType.BOX,
            (0.012, 0.042, 0.042),
            self._transforms([palm], [1]),
            colors=self._array([(0.23, 0.36, 0.45)], wp.vec3),
        )
        self.viewer.log_instances(
            "/proxy/bones",
            "/geometry/bone",
            self._array(bones, wp.transform),
            self._array(scales, wp.vec3),
            self._array([(0.52, 0.70, 0.78)] * len(bones), wp.vec3),
            None,
        )
        self.viewer.log_points(
            "/proxy/joints",
            self._array(joints, wp.vec3),
            radii=0.0072,
            colors=self._array([(0.30, 0.46, 0.55)] * len(joints), wp.vec3),
        )
        self.viewer.log_points(
            "/proxy/pads", self._array(pads, wp.vec3), radii=0.009, colors=self._array([_GEL] * len(pads), wp.vec3)
        )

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
        camera = getattr(self.viewer, "camera", None)
        if camera is not None and hasattr(camera, "set_pivot"):
            camera.set_pivot(target)
        if isinstance(self.viewer, newton.viewer.ViewerGL):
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
        if self.proxy_hand:
            self._render_proxy_hand(poses)
            self._first = False
            return
        transforms = self._transforms([poses[name] for name in self.links], list(self.links.values()))
        for i, name in enumerate(self.links):
            self._instance(f"/hand/{name}", name, transforms[i : i + 1], _appearance(name))
        for finger, (used, faces, indices) in self.gels.items():
            points = np.asarray(self.session.positions[used], dtype=np.float32)
            self._mesh(
                f"/gels/{finger}",
                points,
                indices,
                _normals(points, faces),
                color=_GEL,
                roughness=0.43,
                backface_culling=False,
            )
        self._first = False
