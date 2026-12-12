"""88_05 only: source/FK audit and marker-constrained local arm refit trials.

Downloaded object metadata is inspected as pickle opcodes, never unpickled.
Sparse latent-marker LBS is an approximation, not the original MoSh attachment.
No robot IK, source overwrite, or automatic acceptance of refit trials.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import pickletools
import struct
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/GMR'))
import numpy as np
import smplx
from smplx.lbs import batch_rodrigues, batch_rigid_transform
import torch
from scipy.spatial.transform import Rotation
from motion_pipeline.smplx_adapter import load_human_frames
from general_motion_retargeting.utils.smpl import get_smplx_data


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf-8')


def static_vids(path):
    """Extract only the expected literal str->int dictionary, not pickle code."""
    with zipfile.ZipFile(path) as z:
        stream = io.BytesIO(z.read('markers_latent_vids.npy'))
    version = np.lib.format.read_magic(stream)
    reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
    shape, _, dtype = reader(stream)
    assert shape == () and dtype.hasobject
    ops = list(pickletools.genops(stream.read()))
    start = next(i for i, (op, _, _) in enumerate(ops) if op.name == 'EMPTY_DICT')
    result = {}; key = None
    for op, arg, _ in ops[start+1:]:
        if op.name == 'SETITEMS':
            assert key is None and len(result) == 41
            return result
        if op.name in ('MARK', 'BINPUT', 'LONG_BINPUT'):
            continue
        if op.name == 'BINUNICODE' and key is None:
            assert arg not in result
            key = arg
        elif op.name in ('BININT', 'BININT1', 'BININT2') and key is not None:
            assert 0 <= arg < 10475
            result[key] = int(arg); key = None
        else:
            raise ValueError('Unexpected dictionary opcode; no pickle execution allowed')
    raise ValueError('Missing literal dictionary end')


def c3d(path):
    b = path.read_bytes(); base = (b[0]-1)*512; pos = base+4
    assert b[1] == 80 and b[base+3] == 84
    groups = {}; params = {}
    while True:
        n, g = struct.unpack_from('<bb', b, pos)
        if not n:
            break
        pos += 2; name = b[pos:pos+abs(n)].decode('ascii'); pos += abs(n)
        offset = struct.unpack_from('<h', b, pos)[0]; following = pos+offset; pos += 2
        if g < 0:
            groups[-g] = name
        else:
            kind, ndim = struct.unpack_from('<bB', b, pos); pos += 2
            dims = list(b[pos:pos+ndim]); pos += ndim
            count = int(np.prod(dims)) if dims else 1
            params[g, name] = (kind, dims, b[pos:pos+abs(kind)*count])
        if not offset:
            break
        assert following > pos
        pos = following
    gid = next(g for g, name in groups.items() if name == 'POINT')
    _, dims, payload = params[gid, 'LABELS']; width = dims[0]
    aliases = {'RBAC':'RBAK', 'LWRA':'LIWR', 'LWRB':'LOWR', 'RWRA':'RIWR', 'RWRB':'ROWR'}
    labels = [aliases.get(s, s) for s in [payload[i:i+width].decode('ascii').strip().split(':')[-1]
              for i in range(0, len(payload), width)]]
    first, last = struct.unpack_from('<HH', b, 6)
    count = struct.unpack_from('<H', b, 2)[0]
    start = (struct.unpack_from('<H', b, 16)[0]-1)*512
    points = np.frombuffer(b, '<f4', offset=start, count=(last-first+1)*count*4).reshape(-1, count, 4)
    return labels, points, first


def steps(rotvec):
    rotations = Rotation.from_rotvec(rotvec)
    return np.degrees((rotations[:-1].inv()*rotations[1:]).magnitude())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'evaluation/diagnostics/cmu88_input_audit_v1')
    output = parser.parse_args().output
    output.mkdir(exist_ok=False)
    source = ROOT / 'projects/01_run_up_backflip/derived/cmu_88_05/timing_60fps_v1/88_05_stageii.npz'
    raw = ROOT / 'projects/01_run_up_backflip/motions/88_05_stageii.npz'
    c3d_path = ROOT / 'evaluation/diagnostics/group01_source_c3d_v1/88_05.c3d'
    weight = ROOT / 'assets/body_models/smplx/SMPLX_MALE.pkl'
    with np.load(source, allow_pickle=False) as z:
        keys = ['poses','root_orient','pose_body','pose_hand','pose_jaw','pose_eye','trans','betas','markers','labels','markers_latent','latent_labels']
        a = {k:z[k].copy() for k in keys}
    assert all(np.isfinite(a[k]).all() for k in keys if a[k].dtype.kind in 'fi')
    assert np.array_equal(a['root_orient'], a['poses'][:, :3])
    assert np.array_equal(a['pose_body'], a['poses'][:, 3:66])
    assert np.array_equal(a['pose_jaw'], a['poses'][:, 66:69])
    assert np.array_equal(a['pose_eye'], a['poses'][:, 69:75])
    assert np.array_equal(a['pose_hand'], a['poses'][:, 75:])
    labels = a['labels'].tolist(); latent_labels = a['latent_labels'].tolist()
    vids = static_vids(source)
    clabels, observed, cfirst = c3d(c3d_path)
    cols = [clabels.index(label) for label in labels]
    assert np.array_equal(observed[:, cols, :3].astype(float)/1000, a['markers'])
    c3d_info = {label: {'invalid_source_indices': np.where(observed[:, j, 3] < 0)[0].tolist(),
        'zero_residual_frames': int((observed[:, j, 3] == 0).sum())} for label, j in zip(labels, cols)}
    torch.set_num_threads(4)
    spec = json.loads((ROOT/'configs/models.local.json').read_text(encoding='utf-8'))['smplx']
    frames, hp, hq, names, parents, adapter_meta = load_human_frames(source, spec, ROOT, np.arange(149))
    model = smplx.create(str(ROOT/'assets/body_models'), model_type='smplx', gender='male',
        ext='pkl', num_betas=16, use_pca=False, flat_hand_mean=True)
    model.eval(); model.requires_grad_(False)
    # Use float32 pose convention of the project and pinned upstream.
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)
    beta = tensor(a['betas'])
    v_shaped = model.v_template + torch.einsum('vci,i->vc', model.shapedirs, beta)
    J = torch.einsum('jv,vc->jc', model.J_regressor, v_shaped)
    marker_vids = torch.tensor([vids[n] for n in labels])
    marker_points = tensor(a['markers_latent'][[latent_labels.index(n) for n in labels]])
    marker_pose_dirs = model.posedirs.reshape(486, -1, 3)[:, marker_vids].reshape(486, -1)
    marker_weights = model.lbs_weights[marker_vids]
    def sparse(pose, latent=True):
        n = len(pose)
        rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(n, 55, 3, 3)
        _, transforms = batch_rigid_transform(rotations, J[None].expand(n, -1, -1), model.parents)
        features = (rotations[:, 1:] - torch.eye(3)).reshape(n, -1)
        points = marker_points if latent else v_shaped[marker_vids]
        posed = points[None] + (features @ marker_pose_dirs).reshape(n, len(labels), 3)
        T = torch.einsum('vj,njkl->nvkl', marker_weights, transforms)
        homogeneous = torch.cat([posed, torch.ones(n, len(labels), 1)], dim=-1)
        return torch.einsum('nvkl,nvl->nvk', T, homogeneous)[:, :, :3]
    sparse_error = 0.; upstream_pos_error = 0.; upstream_rot_error = 0.; full_hand_body_error = 0.
    predicted = []
    for begin in range(0, 149, 16):
        ids = np.arange(begin, min(begin+16, 149)); n = len(ids)
        common = dict(betas=beta[None].expand(n,-1), global_orient=tensor(a['root_orient'][ids]),
            body_pose=tensor(a['pose_body'][ids]), transl=tensor(a['trans'][ids]), expression=torch.zeros(n,10), return_full_pose=True)
        with torch.no_grad():
            # Only body joints 0..21 are compared; their FK is independent of finger means.
            zero = model(**common, left_hand_pose=torch.zeros(n,45),
                right_hand_pose=torch.zeros(n,45), jaw_pose=torch.zeros(n,3), leye_pose=torch.zeros(n,3), reye_pose=torch.zeros(n,3), return_verts=False)
            # Body joints 0..21 do not depend on finger parameters. Check against source full pose too.
            full = model(**common, left_hand_pose=tensor(a['pose_hand'][ids,:45]), right_hand_pose=tensor(a['pose_hand'][ids,45:]),
                jaw_pose=tensor(a['pose_jaw'][ids]), leye_pose=tensor(a['pose_eye'][ids,:3]), reye_pose=tensor(a['pose_eye'][ids,3:]), return_verts=True)
            s = sparse(tensor(a['poses'][ids]), latent=False) + tensor(a['trans'][ids])[:,None]
            sparse_error = max(sparse_error, float(torch.max(torch.abs(s-full.vertices[:, marker_vids]))))
            predicted.append((sparse(tensor(a['poses'][ids])) + tensor(a['trans'][ids])[:,None]).numpy())
            full_hand_body_error = max(full_hand_body_error, float(np.max(np.abs(full.joints[:,:22].numpy()-hp[ids,:22]))))
            for j, frame in enumerate(ids):
                native = get_smplx_data(None, model, zero, j)
                for body in names[:22]:
                    idx = names.index(body)
                    upstream_pos_error = max(upstream_pos_error, float(np.max(np.abs(native[body][0]-hp[frame,idx]))))
                    r = Rotation.from_quat([native[body][1], hq[frame,idx]], scalar_first=True)
                    upstream_rot_error = max(upstream_rot_error, float(np.degrees((r[0].inv()*r[1]).magnitude())))
    assert sparse_error < 2e-6 and upstream_pos_error < 2e-6 and upstream_rot_error < 1e-5 and full_hand_body_error < 2e-6
    predicted = np.concatenate(predicted)
    # Local refit holds root, shape, right arm, hands and all other body angles fixed.
    # Source frames 32 and 69 are fixed endpoints. Trial poses change only left elbow and wrist in 33..68.
    ids = np.arange(32, 70); base_pose = tensor(a['poses'][ids]); translation = tensor(a['trans'][ids])[:,None]
    selected_joints = [18, 20]  # SMPL-X left elbow and wrist in the full 55-joint pose.
    assert names[18] == 'left_elbow' and names[20] == 'left_wrist'
    variable_columns = np.array([3*j+k for j in selected_joints for k in range(3)])
    marker_ids = [labels.index(n) for n in ['LELB','LFRM','LIWR','LOWR','LFIN']]
    observed_arm = tensor(a['markers'][ids][:,marker_ids])
    base_array = base_pose.numpy()
    baseline_residual = np.linalg.norm(predicted[ids][:,marker_ids]-a['markers'][ids][:,marker_ids], axis=-1)
    trials = {}
    for temporal in (0., .02, .1):
        delta = torch.zeros(len(ids)-2, 6, requires_grad=True)
        optimizer = torch.optim.LBFGS([delta], lr=.5, max_iter=100, tolerance_grad=1e-7, line_search_fn='strong_wolfe')
        history=[]
        def assemble():
            pose = base_pose.clone(); pose[1:-1, variable_columns] = pose[1:-1, variable_columns] + delta
            return pose
        def closure():
            optimizer.zero_grad(); pose = assemble()
            pred = sparse(pose) + translation
            residual = (pred[:,marker_ids] - observed_arm) / .02
            data_loss = torch.nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual), beta=1.)
            r = batch_rodrigues(pose[:,variable_columns].reshape(-1,3)).reshape(len(ids),2,3,3)
            # Chordal SO(3) second differences; no axis-angle or quaternion component smoothing.
            acceleration = (r[2:] - 2*r[1:-1] + r[:-2]).square().mean()
            prior = delta.square().mean()
            loss = data_loss + temporal * acceleration + .002*prior
            loss.backward(); history.append(float(loss.detach()))
            return loss
        optimizer.step(closure)
        with torch.no_grad():
            pose = assemble(); pred = (sparse(pose)+translation).numpy()
        trial = a['poses'].copy(); trial[ids] = pose.numpy()
        assert np.array_equal(trial[:32], a['poses'][:32]) and np.array_equal(trial[70:], a['poses'][70:])
        # Endpoint float32 roundoff is not propagated: restore every non-variable component exactly.
        corrected = a['poses'].copy(); corrected[np.ix_(ids[1:-1],variable_columns)] = trial[np.ix_(ids[1:-1],variable_columns)]
        residual = np.linalg.norm(pred[:,marker_ids]-a['markers'][ids][:,marker_ids], axis=-1)
        wrist_step = steps(corrected[:,60:63]); elbow_step = steps(corrected[:,54:57])
        label = str(temporal).replace('.','p')
        np.savez_compressed(output/f'trial_temporal_{label}.npz', poses=corrected, source_indices=ids,
            predicted_markers_m=pred, marker_names=np.array(labels), left_arm_residual_m=residual)
        trials[label] = {'temporal_cost':temporal,'function_evaluations':len(history),'loss_final':history[-1],
            'left_wrist_max_local_step_deg':float(wrist_step.max()), 'left_wrist_peak_60_61_deg':float(wrist_step[60]),
            'left_elbow_max_local_step_deg':float(elbow_step.max()),
            'five_marker_window_mean_error_m':float(residual.mean()),'five_marker_window_p95_error_m':float(np.percentile(residual,95)),
            'per_marker_mean_error_m':dict(zip(['LELB','LFRM','LIWR','LOWR','LFIN'], residual.mean(axis=0).tolist())),
            'acceptance':'diagnostic_only_not_promoted'}
        print('trial',label,trials[label],flush=True)
    rows=[]; wrist_steps=steps(a['poses'][:,60:63]); elbow_steps=steps(a['poses'][:,54:57])
    for frame in range(148):
        row={'source_before':frame,'source_after':frame+1,'c3d_before':frame+cfirst,'c3d_after':frame+1+cfirst,
            'time_s':frame/60,'wrist_local_step_deg':float(wrist_steps[frame]),'elbow_local_step_deg':float(elbow_steps[frame])}
        for name in ['LIWR','LOWR','LFIN','LFRM','LELB']:
            j=labels.index(name);row[name+'_displacement_m']=float(np.linalg.norm(a['markers'][frame+1,j]-a['markers'][frame,j]))
            row[name+'_approx_fit_error_m']=float(np.linalg.norm(predicted[frame,j]-a['markers'][frame,j]))
        rows.append(row)
    with (output/'source_intervals.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'code_sha256':sha(__file__),
        'question':'Is 88_05 wrist discontinuity introduced by parsing/FK, source observations, or fitted human pose; can local refitting improve the evidence?',
        'source':str(source.relative_to(ROOT)),'input_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [source,raw,c3d_path,weight,ROOT/'motion_pipeline/smplx_adapter.py',ROOT/'third_party/GMR/general_motion_retargeting/utils/smpl.py']},
        'time':{'fps':60,'frames':149,'c3d_absolute_range':[122,270],'all_native_samples_preserved':True},
        'conventions':{'coordinates':'source metres, Z up, no axis change','rotation':'local axis-angle; true relative SO(3) angle; stored FK quaternion wxyz'},
        'field_layout_consistent':True,'all_matched_c3d_xyz_equal':True,'c3d_quality_flags':c3d_info,
        'fk_verification':{'pinned_upstream_get_smplx_data_max_body_position_difference_m':upstream_pos_error,
            'pinned_upstream_get_smplx_data_max_body_orientation_difference_deg':upstream_rot_error,
            'source_fingers_vs_baseline_max_body_position_difference_m':full_hand_body_error,
            'sparse_vertex_lbs_vs_official_mesh_max_difference_m':sparse_error},
        'source_left_wrist_local_peak_deg':float(wrist_steps.max()),'source_left_wrist_ge30_pairs':np.where(wrist_steps>=30)[0].tolist(),
        'marker_model':'Approximate: stored latent marker canonical positions, nearest stored vertex skin weights and pose blend directions; not MoSh exact surface attachment',
        'refit_policy':{'changed_frames':[33,68],'changed_joints':['left_elbow','left_wrist'],'held_fixed':'root, shape, other body joints, fingers, face, observations and time',
            'marker_labels':['LELB','LFRM','LIWR','LOWR','LFIN'],'huber_scale_m':.02,'source_pose_prior':.002,
            'fixed_endpoint_indices':[32,69],'temporal':'second matrix differences on SO(3), chordal penalty'},
        'baseline_five_marker_window_mean_error_m':float(baseline_residual.mean()),'trials':trials,
        'quality_status':'input_diagnosis_and_refit_candidates_pending_validation',
        'references':{'c3d_residual_spec':'https://www.c3d.org/HTML/Documents/3ddatafloatingpointformat.htm'},
        'limitations':['All left arm C3D fourth values are zero: processed data, not a measured uncertainty or proof of marker correctness',
            'Sparse latent attachment is approximate; fitting improvements are in-sample, not independent accuracy validation',
            'No output motion or raw input overwritten; trials have not entered robot IK',
            'No true wrist rotation ground truth or manual source-image inspection']}
    result['output_hashes']={p.name:sha(p) for p in output.glob('*.npz')}
    save(output/'report.json',result)
    print(json.dumps(result['fk_verification'],indent=2),flush=True)


if __name__=='__main__':
    main()
