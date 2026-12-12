"""G1 experiment runner: explicit human FK -> upstream GMR -> G1 diagnostics.

No dynamics, training, K1 experiment or robot connection is performed.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT/'third_party/GMR'))
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
import torch
from motion_pipeline.smplx_adapter import load_human_frames
from general_motion_retargeting import GeneralMotionRetargeting, params


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config_path, output=None, *, source_override=None, motion_override=None,
        allow_timing_conflict=False, model_cache=None, progress_every=10, hash_cache=None):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if config['robot'] != 'unitree_g1':
        raise ValueError('Current research scope permits only the G1 baseline')
    if (config['hand_face_policy'] != 'upstream_zero' or config['height_policy'] != 'upstream_beta0_heuristic'
            or config['sampling'] != 'integer_stride_from_original_timestamps'):
        raise ValueError('Unsupported baseline adaptation policy')
    models = json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    if source_override is None:
        dataset = json.loads((PROJECT/'configs/datasets.local.json').read_text(encoding='utf-8'))['cmu']
        with (PROJECT/dataset['catalog']).open(encoding='utf-8-sig', newline='') as f:
            source = next(row for row in csv.DictReader(f) if row['motion_id']==config['motion_id'])
        motion = Path(dataset['root'])/source['relative_path']
    else:
        source = dict(source_override)
        motion = Path(motion_override)
    if sha(motion) != source['sha256']:
        raise ValueError('Source SHA-256 does not match catalog')
    src_fps = float(source['fps'])
    timing_conflict = float(source['original_cmu_fps']) != src_fps
    if timing_conflict and not allow_timing_conflict:
        raise ValueError('Resolve conflicting original/declared FPS before baseline')
    ratio = src_fps/config['target_fps']
    if ratio < 1 or not ratio.is_integer():
        raise ValueError('This baseline supports only integer stride downsampling')
    with np.load(motion, allow_pickle=False) as z:
        if float(z['mocap_frame_rate']) != src_fps or len(z['trans']) != int(source['frames']):
            raise ValueError('Source timing/frames differ from catalog')
    indices = np.arange(0,int(source['frames']),int(ratio))
    timestamps = indices/src_fps
    output = output or PROJECT/'experiments'/config['experiment_id']/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(2)
    print(f'Human FK: {len(indices)} samples from {source["frames"]} original frames', flush=True)
    frames, human_pos, human_quat, names, parents, body_info = load_human_frames(
        motion, models['smplx'], PROJECT, indices, config['body_batch_size'], model_cache=model_cache)
    robot = models['robots'][config['robot']]
    ik_path = PROJECT/config.get('ik_config', robot['ik_config'])
    # Registry overrides are process-local; the pinned upstream source is never edited.
    params.ROBOT_XML_DICT['unitree_g1'] = PROJECT/robot['mjcf']
    params.IK_CONFIG_DICT['smplx']['unitree_g1'] = ik_path
    retarget = GeneralMotionRetargeting(src_human='smplx', tgt_robot='unitree_g1',
        actual_human_height=body_info['height_proxy_m'], solver=config['solver'],
        damping=config['damping'], verbose=False, use_velocity_limit=config['use_velocity_limit'])
    model = retarget.model
    data = mujoco.MjData(model)
    joint_ids = [i for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    addresses = np.array([model.jnt_qposadr[i] for i in joint_ids])
    joint_names = [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) for i in joint_ids]
    limits = model.jnt_range[joint_ids]
    limited = model.jnt_limited[joint_ids].astype(bool)
    if len(joint_ids)!=29 or not np.array_equal(addresses,np.arange(7,36)):
        raise ValueError('Robot qpos ordering is not expected G1 free root + 29 joints')
    mapping = json.loads(ik_path.read_text(encoding='utf-8'))
    qposes, robot_pos, target_pos, diagnostics, residuals = [], [], [], [], []
    target_names = list(retarget.human_scale_table)
    for i, frame in enumerate(frames):
        qpos = retarget.retarget(frame, offset_to_ground=config['offset_to_ground'])
        if qpos.shape!=(36,) or not np.isfinite(qpos).all():
            raise ValueError(f'Invalid G1 result at frame {i}')
        data.qpos[:] = qpos
        mujoco.mj_forward(model,data)
        violations = np.maximum(limits[:,0]-qpos[addresses],qpos[addresses]-limits[:,1])
        max_violation = float(np.maximum(violations[limited],0).max())
        diagnostics.append({'frame':i,'source_frame':int(indices[i]),'time_s':float(timestamps[i]),
            'root_z_m':float(qpos[2]),'joint_limit_violation_rad':max_violation,
            'task1_error_mixed_units':float(retarget.error1()),
            'task2_error_mixed_units':float(retarget.error2())})
        for table in ('ik_match_table1','ik_match_table2'):
            for robot_body, entry in mapping[table].items():
                human_name, pos_weight, rot_weight, _, _ = entry
                if not (pos_weight or rot_weight):
                    continue
                bid = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,robot_body)
                pos, quat = retarget.scaled_human_data[human_name]
                orientation = Rotation.from_matrix(data.xmat[bid].reshape(3,3))
                angle = (Rotation.from_quat(quat,scalar_first=True).inv()*orientation).magnitude()
                residuals.append({'frame':i,'time_s':float(timestamps[i]),'table':table,
                    'robot_body':robot_body,'human_joint':human_name,'position_weight':pos_weight,
                    'orientation_weight':rot_weight,'position_error_m':float(np.linalg.norm(data.xpos[bid]-pos)),
                    'orientation_error_deg':float(np.degrees(angle))})
        qposes.append(qpos.copy())
        robot_pos.append(data.xpos.copy())
        target_pos.append(np.stack([retarget.scaled_human_data[n][0] for n in target_names]))
        if progress_every and (i+1)%progress_every==0:
            print(f'G1 IK {i+1}/{len(frames)}',flush=True)
    qposes, robot_pos = np.stack(qposes), np.stack(robot_pos)
    body_names = [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or 'world' for i in range(model.nbody)]
    np.savez_compressed(output/'trace.npz',qpos_wxyz=qposes,timestamps_s=timestamps,
        source_frame_indices=indices,human_positions_m=human_pos,human_quaternions_wxyz=human_quat,
        human_joint_names=np.array(names),human_parents=parents,robot_positions_m=robot_pos,
        robot_body_names=np.array(body_names),robot_parents=model.body_parentid.copy(),
        scaled_target_positions_m=np.stack(target_pos),scaled_target_names=np.array(target_names),
        robot_joint_names=np.array(joint_names))
    with (output/'robot_motion.pkl').open('wb') as f:
        pickle.dump({'fps':config['target_fps'],'root_pos':qposes[:,:3],
            'root_rot':qposes[:,[4,5,6,3]],'dof_pos':qposes[:,7:],
            'local_body_pos':None,'link_body_list':None},f)
    write_csv(output/'frames.csv',diagnostics)
    write_csv(output/'mapping_errors.csv',residuals)
    active_pos = [r['position_error_m'] for r in residuals if r['position_weight']>0]
    active_rot = [r['orientation_error_deg'] for r in residuals if r['orientation_weight']>0]
    velocities = np.diff(qposes[:,7:],axis=0)/np.diff(timestamps)[:,None]
    provenance_paths = [config_path,PROJECT/robot['mjcf'],ik_path,
        PROJECT/'scripts/run_g1_baseline.py',PROJECT/'motion_pipeline/smplx_adapter.py',
        PROJECT/'third_party/GMR/general_motion_retargeting/motion_retarget.py',
        PROJECT/'third_party/GMR/general_motion_retargeting/params.py',
        PROJECT/models['smplx']['model_root']/'smplx'/f"SMPLX_{body_info['gender'].upper()}.{models['smplx']['extension']}"]
    commit = subprocess.check_output(['git','-C',str(PROJECT/'third_party/GMR'),'rev-parse','HEAD'],text=True).strip()
    if commit != models['upstream']['revision']:
        raise ValueError('Upstream commit differs from model configuration')
    def input_sha(path):
        path = Path(path).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if hash_cache is None:
            return sha(path)
        if key not in hash_cache:
            hash_cache[key] = sha(path)
        return hash_cache[key]
    report = {'status':'completed_kinematic_baseline','config':config,'source':source,
        'source_path':str(motion),'gmr_commit':commit,
        'ik_config_path':ik_path.relative_to(PROJECT).as_posix(),
        'input_hashes':{str(Path(path).resolve().relative_to(PROJECT)):input_sha(path) for path in provenance_paths},
        'environment':{pkg:importlib.metadata.version(pkg) for pkg in ('numpy','torch','smplx','mujoco','mink','qpsolvers','daqp')},
        'time':{'source_fps':src_fps,'original_cmu_fps':float(source['original_cmu_fps']),
            'timing_status':'unverified_fps_conflict' if timing_conflict else 'metadata_agree_not_independently_verified',
            'timing_policy':'Use NPZ declared time without asserting original CMU time is correct',
            'target_fps':config['target_fps'],'source_frames':int(source['frames']),
            'output_frames':len(qposes),'first_source_index':int(indices[0]),'last_source_index':int(indices[-1]),
            'timestamp_span_s':float(timestamps[-1]-timestamps[0]),'stride':int(ratio)},
        'conventions':{'units':'meters and radians','world_axis':'Z up (AMASS/GMR assumption)',
            'trace_quaternion':'wxyz','pkl_root_rot':'xyzw','human_orientation':'parent-global rotation * local rotation',
            'joint_order':joint_names},'human_adapter':body_info,
        'ik':{'max_additional_iterations_per_table':retarget.max_iter,'persistent_warm_start':True,
            'solver_timestep_s':model.opt.timestep,'timestep_note':'IK integration step, distinct from source/output sampling'},
        'metrics':{'all_finite':True,'max_joint_limit_violation_rad':max(r['joint_limit_violation_rad'] for r in diagnostics),
            'position_residual_mean_m':float(np.mean(active_pos)),'position_residual_p95_m':float(np.percentile(active_pos,95)),
            'orientation_residual_mean_deg':float(np.mean(active_rot)),
            'max_joint_velocity_rad_s':float(np.max(np.abs(velocities))),
            'root_quaternion_max_norm_error':float(np.max(np.abs(np.linalg.norm(qposes[:,3:7],axis=1)-1)))},
        'limitations':['No contact, collision, foot-sliding or dynamics validation',
            'Residuals use scaled and offset targets; duplicated table entries are included',
            'No acceptable-motion threshold or real robot feasibility conclusion',
            'Unfiltered integer decimation is a timing-preserving control baseline, not general motion resampling',
            'Human height is an upstream beta0 heuristic; hands/face use zero input parameters',
            'K1 and reinforcement learning are not run'],
        'elapsed_s':round(time.monotonic()-started,2)}
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(output),'frames':len(qposes),'metrics':report['metrics']}),flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=PROJECT/'configs/experiments/0001_g1_walk_baseline.json')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    run(a.config, a.output)


if __name__=='__main__':
    main()
