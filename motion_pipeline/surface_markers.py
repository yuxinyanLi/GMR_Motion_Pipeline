"""Marker offsets transported by a local frame on a posed mesh surface.

Independent tensor implementation of three-point orthonormal-frame geometry.
Unlike skinning an off-surface point with one vertex's weights, this transports
the marker offset with the deformed surface frame. Validate against source-fit
markers before using it to estimate a new human pose.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree
from smplx.lbs import batch_rodrigues, batch_rigid_transform


def frame_basis(vertices):
    # (..., markers, three anchors, xyz) -> (..., markers, xyz, basis column)
    a = vertices[..., 1, :] - vertices[..., 0, :]
    b = vertices[..., 2, :] - vertices[..., 0, :]
    x = torch.nn.functional.normalize(a, dim=-1)
    z = torch.nn.functional.normalize(torch.linalg.cross(a, b), dim=-1)
    y = torch.linalg.cross(x, z)
    return torch.stack([x, z, y], dim=-1)


class SurfaceMarkers:
    def __init__(self, model, betas, canonical_vertices, marker_points):
        self.model = model
        self.shape = model.v_template + torch.einsum('vci,i->vc', model.shapedirs, betas)
        self.joints = torch.einsum('jv,vc->jc', model.J_regressor, self.shape)
        canonical = canonical_vertices.detach()
        points = marker_points.detach()
        _, nearest = cKDTree(canonical.cpu().numpy()).query(points.cpu().numpy(), k=8)
        anchors = nearest[:, :3].copy()
        # Fail explicitly rather than inventing a frame for a collinear triangle.
        triangles = canonical[torch.as_tensor(anchors)]
        area = torch.linalg.vector_norm(torch.linalg.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]), dim=-1)
        if bool((area < 1e-10).any()):
            raise ValueError('Degenerate nearest surface anchors; inspect attachment')
        self.anchors = anchors
        self.indices = torch.as_tensor(anchors.reshape(-1), dtype=torch.long)
        basis = frame_basis(triangles)
        self.coefficients = torch.einsum('mij,mi->mj', basis, points-triangles[:, 0])
        self.skin = model.lbs_weights[self.indices]
        self.pose_directions = model.posedirs.reshape(486, -1, 3)[:, self.indices].reshape(486, -1)
        self.minimum_canonical_triangle_area = float(area.min())

    def __call__(self, pose, translation, local_rotation_overrides=None):
        n = len(pose)
        rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(n, 55, 3, 3)
        if local_rotation_overrides:
            rotations = rotations.clone()
            for joint, matrix in local_rotation_overrides.items():
                rotations[:, joint] = matrix
        _, transforms = batch_rigid_transform(rotations, self.joints[None].expand(n, -1, -1), self.model.parents)
        eye = torch.eye(3, dtype=pose.dtype, device=pose.device)
        feature = (rotations[:, 1:] - eye).reshape(n, -1)
        vertices = self.shape[self.indices][None] + (feature @ self.pose_directions).reshape(n, -1, 3)
        transform = torch.einsum('vj,njkl->nvkl', self.skin, transforms)
        homogeneous = torch.cat([vertices, torch.ones_like(vertices[..., :1])], dim=-1)
        deformed = torch.einsum('nvkl,nvl->nvk', transform, homogeneous)[..., :3]
        triangles = deformed.reshape(n, -1, 3, 3)
        basis = frame_basis(triangles)
        return triangles[:, :, 0] + torch.einsum('nmij,mj->nmi', basis, self.coefficients) + translation[:, None]
