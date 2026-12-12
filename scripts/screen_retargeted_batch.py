"""Screen complete G1 clips for numerical defects and large pose steps.

Thresholds select review candidates; they are not actuator or training limits.
No motion is changed and no retargeting, dynamics or training is performed.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import csv
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,default=PROJECT/'data/indexes/retargeting/run_20261212_projects_v1/index.json')
    p.add_argument('--output',type=Path,default=PROJECT/'evaluation/reports/projects_g1_screen_v1.json')
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError('Preserve earlier screening; select a new output')
    assignments=json.loads(args.index.read_text(encoding='utf-8'))
    groups={}
    for row in assignments: groups.setdefault(row['source_sha256'],[]).append(row)
    models=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    xml=PROJECT/models['robots']['unitree_g1']['mjcf']
    model=mujoco.MjModel.from_xml_path(str(xml))
    joint_ids=np.array([i for i in range(model.njnt) if model.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE])
    expected_names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,int(i)) for i in joint_ids]
    limited=model.jnt_limited[joint_ids].astype(bool);limits=model.jnt_range[joint_ids]
    rows=[]
    for n,group in enumerate(groups.values(),1):
        row=group[0]; folder=PROJECT/row['output_dir']
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
        for name in ('trace.npz','report.json'):
            if sha(folder/name)!=integrity[name]:raise ValueError(f'Changed export: {folder/name}')
        if sha(xml)!=report['input_hashes'][str(xml.relative_to(PROJECT))]:raise ValueError('Robot XML changed')
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            q=z['qpos_wxyz'];times=z['timestamps_s'];indices=z['source_frame_indices'];names=z['robot_joint_names'].tolist()
        errors=[]
        if not np.isfinite(q).all() or not np.isfinite(times).all():errors.append('nonfinite')
        if names!=expected_names or q.shape!=(len(times),36):errors.append('layout')
        dt=np.diff(times)
        if len(times)<3 or np.any(dt<=0):errors.append('time_order')
        if errors:raise ValueError(f'{row["motion_id"]}: basic data defects {errors}')
        quat_error=float(np.max(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1)))
        violation=float(np.maximum(np.maximum(limits[:,0]-q[:,7:],q[:,7:]-limits[:,1])[:,limited],0).max())
        if quat_error>1e-6:errors.append('quaternion_norm')
        if violation>1e-6:errors.append('joint_limit')
        if not np.allclose(dt,1/report['time']['target_fps'],atol=1e-9):errors.append('sample_spacing')
        angle_steps=np.degrees(np.abs(np.diff(q[:,7:],axis=0)))
        root_steps=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)
        root_turns=np.degrees((Rotation.from_quat(q[:-1,3:7],scalar_first=True).inv()*Rotation.from_quat(q[1:,3:7],scalar_first=True)).magnitude())
        velocity=np.diff(q[:,7:],axis=0)/dt[:,None]
        acceleration=np.diff(velocity,axis=0)/((dt[:-1]+dt[1:])/2)[:,None]
        k,j=np.unravel_index(angle_steps.argmax(),angle_steps.shape)
        root_k=int(root_steps.argmax());rot_k=int(root_turns.argmax())
        joint_flags=angle_steps>=30.;position_flags=root_steps>=.1;rotation_flags=root_turns>=30.
        flags=[]
        if joint_flags.any():flags.append('joint_step_ge_30deg')
        if position_flags.any():flags.append('root_step_ge_0p10m')
        if rotation_flags.any():flags.append('root_turn_ge_30deg')
        rows.append({'motion_id':row['motion_id'],'source_sha256':row['source_sha256'],
            'categories':[r['category'] for r in group],'output_dirs':[r['output_dir'] for r in group],
            'trace_sha256':sha(folder/'trace.npz'),'report_sha256':sha(folder/'report.json'),
            'frames':len(q),'fps':report['time']['target_fps'],'timing_status':row['timing_status'],
            'basic_errors':errors,'review_triggers':flags,'quality_status':'pending_review',
            'max_joint_step_deg':float(angle_steps[k,j]),'peak_joint':names[j],
            'peak_output_pair':[int(k),int(k+1)],'peak_source_pair':indices[k:k+2].tolist(),
            'max_joint_velocity_rad_s':float(np.abs(velocity).max()),
            'max_joint_acceleration_rad_s2':float(np.abs(acceleration).max()),
            'joint_large_step_intervals':int(joint_flags.any(axis=1).sum()),
            'joint_large_step_intervals_after_first_three':int(joint_flags[3:].any(axis=1).sum()),
            'max_root_step_m':float(root_steps[root_k]),'root_peak_output_pair':[root_k,root_k+1],
            'root_peak_source_pair':indices[root_k:root_k+2].tolist(),
            'max_root_turn_deg':float(root_turns[rot_k]),'root_turn_peak_output_pair':[rot_k,rot_k+1],
            'root_turn_peak_source_pair':indices[rot_k:rot_k+2].tolist(),
            'root_large_step_intervals':int(position_flags.sum()),'root_large_turn_intervals':int(rotation_flags.sum()),
            'max_quaternion_norm_error':quat_error,'max_limit_violation_rad':violation,
            'position_residual_mean_m':report['metrics']['position_residual_mean_m']})
        if n%20==0:print(f'Screened {n}/{len(groups)}',flush=True)
    counts={flag:sum(flag in r['review_triggers'] for r in rows)
            for flag in ('joint_step_ge_30deg','root_step_ge_0p10m','root_turn_ge_30deg')}
    result={'status':'screened_for_review_not_quality_acceptance','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'question':'Which complete exported clips contain basic defects or conspicuous sampled pose changes for visual inspection?',
        'hypothesis':'Whole-clip step screening identifies review locations; acrobatics and initialization can also create large steps',
        'index_path':str(args.index.resolve()),'index_sha256':sha(args.index),'screen_code_sha256':sha(__file__),
        'robot_xml_sha256':sha(xml),'classified_exports':len(assignments),'unique_motions':len(rows),
        'thresholds':{'joint_step_deg':30.,'root_step_m':.1,'root_turn_deg':30.,'basic_limit_tolerance_rad':1e-6},
        'threshold_meaning':'Manual review triggers at the recorded sampling rate, not pass/fail or hardware limits',
        'counts':dict(counts,basic_defects=sum(bool(r['basic_errors']) for r in rows),
            any_large_step=sum(bool(r['review_triggers']) for r in rows),
            no_large_step_trigger=sum(not r['review_triggers'] for r in rows),
            timing_conflict=sum(r['timing_status']=='unverified_fps_conflict' for r in rows)),
        'categories':{c:{'assignments':sum(c in r['categories'] for r in rows),
            'large_step_candidates':sum(c in r['categories'] and bool(r['review_triggers']) for r in rows),
            'timing_conflicts':sum(c in r['categories'] and r['timing_status']=='unverified_fps_conflict' for r in rows)}
            for c in sorted({r['category'] for r in assignments})},
        'conventions':{'joint_difference':'Direct scalar differences for bounded G1 joints; no Euler conversion',
            'root_rotation':'Shortest relative SO(3) rotation, invariant to quaternion sign',
            'root_translation':'World XYZ Euclidean displacement','units':'m, s, radians; step angles reported in degrees'},
        'quality_status':'pending_review',
        'limitations':['Threshold crossings are hypotheses for inspection, not proof of bad data',
            'No trigger does not establish good semantics, ground contact, collision clearance or dynamics',
            'FPS-conflicted speed and acceleration remain provisional',
            'No source correction, IK tuning, retargeting, training or hardware execution'],
        'motions':sorted(rows,key=lambda r:r['max_joint_step_deg'],reverse=True)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','unique_motions','classified_exports','counts')},indent=2))


if __name__=='__main__':main()
