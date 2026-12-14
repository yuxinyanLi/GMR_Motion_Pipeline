"""SMPL-X parameters -> named global positions (m) and wxyz orientations.

FK orientations: R_world[j] = R_world[parent[j]] * R_local[j].
Positions come from the official body's LBS/FK, not from integrating rotations.
"""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
import smplx
from smplx.joint_names import JOINT_NAMES
import torch


def load_human_frames(path, body_spec, project, frame_indices, batch_size=16, model_cache=None):
    fields = ('betas', 'root_orient', 'pose_body', 'trans')
    with np.load(path, allow_pickle=False) as data:
        gender = str(data['gender'].item())
        arrays = {key: np.asarray(data[key]).copy() for key in fields}
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError('Non-finite source motion values')
    if arrays['betas'].shape != (body_spec['num_betas'],):
        raise ValueError('Source betas do not match configured body model')
    # Fractional source-frame positions are sampled in rotation space before
    # evaluating the official model, rather than interpolating world FK joints.
    fractional=np.asarray(frame_indices,dtype=float)
    resampled=not np.array_equal(fractional,np.round(fractional))
    if resampled:
        source_grid=np.arange(len(arrays['trans']),dtype=float)
        if fractional.min()<0 or fractional.max()>source_grid[-1]:raise ValueError('Sampling beyond source time range')
        for field in ['root_orient','pose_body']:
            values=arrays[field].reshape(len(source_grid),-1,3)
            arrays[field]=np.stack([Slerp(source_grid,Rotation.from_rotvec(values[:,j]))(fractional).as_rotvec() for j in range(values.shape[1])],axis=1).reshape(len(fractional),-1)
        arrays['trans']=np.stack([np.interp(fractional,source_grid,arrays['trans'][:,j]) for j in range(3)],axis=1)
        frame_indices=np.arange(len(fractional))
    else:frame_indices=np.asarray(frame_indices,dtype=int)
    cache_key = (str((project/body_spec['model_root']).resolve()), gender,
                 body_spec['extension'], body_spec['num_betas'])
    model = model_cache.get(cache_key) if model_cache is not None else None
    if model is None:
        model = smplx.create(str(project/body_spec['model_root']), model_type='smplx',
            gender=gender, ext=body_spec['extension'], num_betas=body_spec['num_betas'],
            use_pca=False, batch_size=1)
        model.eval()
        if model_cache is not None:
            model_cache[cache_key] = model
    parents = model.parents.cpu().numpy()
    names = JOINT_NAMES[:len(parents)]
    frames, positions, quaternions = [], [], []
    for begin in range(0, len(frame_indices), batch_size):
        indices = frame_indices[begin:begin+batch_size]
        n = len(indices)
        tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)
        with torch.no_grad():
            result = model(betas=tensor(arrays['betas']).reshape(1,-1).expand(n,-1),
                global_orient=tensor(arrays['root_orient'][indices]),
                body_pose=tensor(arrays['pose_body'][indices]), transl=tensor(arrays['trans'][indices]),
                left_hand_pose=torch.zeros(n,45), right_hand_pose=torch.zeros(n,45),
                jaw_pose=torch.zeros(n,3), leye_pose=torch.zeros(n,3), reye_pose=torch.zeros(n,3),
                expression=torch.zeros(n,model.num_expression_coeffs),
                return_full_pose=True, return_verts=False)
        xyz = result.joints[:,:len(parents)].cpu().numpy()
        local_rotvec = result.full_pose.reshape(n,len(parents),3).cpu().numpy()
        for i in range(n):
            world = []
            for j, parent in enumerate(parents):
                local = Rotation.from_rotvec(local_rotvec[i,j])
                world.append(local if parent < 0 else world[parent]*local)
            quat = np.stack([rotation.as_quat(scalar_first=True) for rotation in world])
            if not np.isfinite(xyz[i]).all() or not np.isfinite(quat).all():
                raise ValueError('Non-finite human FK result')
            frames.append({name:(xyz[i,j].copy(),quat[j].copy()) for j,name in enumerate(names)})
            positions.append(xyz[i].copy())
            quaternions.append(quat)
    return frames, np.stack(positions), np.stack(quaternions), names, parents, {
        'gender':gender, 'height_proxy_m':float(1.66+0.1*arrays['betas'][0]),
        'height_proxy_warning':'Upstream beta0 heuristic; not a measured physical height',
        'hand_face_policy':'Upstream baseline zero input parameters; model pose mean still applies'}
