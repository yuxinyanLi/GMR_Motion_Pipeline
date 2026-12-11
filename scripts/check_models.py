"""Headless robot/body model checks. Does not solve IK, retarget or simulate motion."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]


def file_sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_robot(name, spec):
    import mujoco
    import numpy as np
    path = PROJECT/spec['mjcf']
    ik_path = PROJECT/spec['ik_config']
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if not np.isfinite(data.xpos).all():
        raise ValueError('Non-finite body positions at default pose')
    ik = json.loads(ik_path.read_text(encoding='utf-8'))
    bodies = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)}
    if ik['robot_root_name'] != spec['root_body'] or spec['root_body'] not in bodies:
        raise ValueError('Robot root does not match IK configuration')
    referenced = set(ik.get('ik_match_table1', {})) | set(ik.get('ik_match_table2', {}))
    if referenced-bodies:
        raise ValueError(f'Unknown robot bodies in mapping: {sorted(referenced-bodies)}')
    joints = []
    for i in range(model.njnt):
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        joints.append({'name': mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i),
                       'type': int(model.jnt_type[i]), 'limited': bool(model.jnt_limited[i]),
                       'range_rad': model.jnt_range[i].tolist(),
                       'qpos_address': int(model.jnt_qposadr[i])})
    if len(joints) != spec['expected_dof']:
        raise ValueError(f"Expected {spec['expected_dof']} joints, found {len(joints)}")
    return {'status': 'ready', 'mjcf': spec['mjcf'], 'mjcf_sha256': file_sha256(path),
            'ik_config': spec['ik_config'], 'ik_sha256': file_sha256(ik_path),
            'dof': len(joints), 'nq': model.nq, 'nv': model.nv, 'actuators': model.nu,
            'meshes_loaded': model.nmesh, 'mapping_bodies_checked': len(referenced),
            'root_body': spec['root_body'], 'joints': joints}


def check_body(spec):
    import smplx
    import torch
    import numpy as np
    root = PROJECT/spec['model_root']
    paths = {g: root/'smplx'/f"SMPLX_{g.upper()}.{spec['extension']}" for g in spec['genders']}
    missing = [str(p.relative_to(PROJECT)) for p in paths.values() if not p.is_file()]
    if missing:
        return {'status': 'missing_licensed_weights', 'missing': missing,
                'runtime_imports': 'passed',
                'download_url': spec['download_url'], 'license_acceptance': 'user_required'}
    result = {'status': 'ready', 'genders': {}}
    sample_path = PROJECT/spec['sample_motion']
    with np.load(sample_path, allow_pickle=False) as motion:
        sample_gender = str(motion['gender'].item())
        params = {k: motion[k].copy() for k in ('betas', 'root_orient', 'pose_body', 'pose_hand', 'pose_jaw', 'pose_eye', 'trans')}
    for gender, path in paths.items():
        model = smplx.create(str(root), model_type='smplx', gender=gender,
                             ext=spec['extension'], use_pca=spec['use_pca'],
                             num_betas=spec['num_betas'], batch_size=1)
        with torch.no_grad():
            out = model()
        if not torch.isfinite(out.joints).all():
            raise ValueError(f'Non-finite SMPL-X joints: {gender}')
        result['genders'][gender] = {'status': 'loaded', 'sha256': file_sha256(path),
                                      'joints': list(out.joints.shape), 'vertices': list(out.vertices.shape)}
        if gender == sample_gender:
            tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)
            with torch.no_grad():
                sample = model(betas=tensor(params['betas']).reshape(1,-1),
                    global_orient=tensor(params['root_orient'][:1]), body_pose=tensor(params['pose_body'][:1]),
                    left_hand_pose=tensor(params['pose_hand'][:1,:45]), right_hand_pose=tensor(params['pose_hand'][:1,45:]),
                    jaw_pose=tensor(params['pose_jaw'][:1]), leye_pose=tensor(params['pose_eye'][:1,:3]),
                    reye_pose=tensor(params['pose_eye'][:1,3:]), transl=tensor(params['trans'][:1]))
            if not torch.isfinite(sample.joints).all():
                raise ValueError('Non-finite CMU sample joints')
            result['sample_frame_check'] = {'status': 'passed', 'motion': spec['sample_motion'], 'frames_checked': 1}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path)
    p.add_argument('--output', type=Path, default=PROJECT/'evaluation/reports/models_setup.json')
    p.add_argument('--require-all', action='store_true', help='Fail when licensed body weights are missing')
    a = p.parse_args()
    local = PROJECT/'configs/models.local.json'
    config_path = a.config or (local if local.is_file() else PROJECT/'configs/models.example.json')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'gmr_retargeting_started': False, 'upstream': config['upstream'], 'robots': {}, 'dependencies': {}}
    for name in ('mujoco', 'smplx', 'torch', 'numpy', 'scipy'):
        try: report['dependencies'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: report['dependencies'][name] = None
    for name, spec in config['robots'].items():
        try: report['robots'][name] = check_robot(name, spec)
        except Exception as exc: report['robots'][name] = {'status': 'failed', 'error': str(exc)}
    try: report['smplx'] = check_body(config['smplx'])
    except Exception as exc: report['smplx'] = {'status': 'failed', 'error': str(exc)}
    robots_ready = all(r['status'] == 'ready' for r in report['robots'].values())
    report['status'] = ('ready' if robots_ready and report['smplx']['status'] == 'ready'
                        else 'robots_ready_body_weights_missing' if robots_ready and report['smplx']['status'] == 'missing_licensed_weights'
                        else 'failed')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'robots': {k:v['status'] for k,v in report['robots'].items()},
                      'smplx': report['smplx']['status'], 'report': str(a.output)}, ensure_ascii=False, indent=2))
    return int(report['status'] == 'failed' or (a.require_all and report['status'] != 'ready'))


if __name__ == '__main__':
    sys.exit(main())
