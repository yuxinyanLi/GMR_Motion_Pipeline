"""Retarget all 149 samples at the C3D-verified 60 Hz clock.

Creates an unchanged-mapping timing control and a separately labeled combined
revision candidate. The combined profile is a retest of previous factors, not
an isolated causal experiment. Nothing is marked training-ready.
"""
import copy
from contextlib import redirect_stdout
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import pickle
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'scripts'))
from run_g1_baseline import run,write_csv
from retarget_projects_g1 import portable_export
from general_motion_retargeting import GeneralMotionRetargeting,params
import mujoco,mink,numpy as np
from scipy.spatial.transform import Rotation


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    timing=json.loads((PROJECT/'evaluation/reports/cmu_88_05_timing_verified_v1.json').read_text(encoding='utf-8'))
    source=PROJECT/timing['derived_path']
    if sha(source)!=timing['derived_sha256']:raise ValueError('Corrected input changed')
    parent=PROJECT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_88_05/run_20261212_projects_v1'
    old=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    control=parent.parent/'run_20261212_group01_native60_control'
    candidate=parent.parent/'run_20261212_group01_native60_candidate'
    if control.exists() or candidate.exists():raise FileExistsError('Preserve existing revisions')
    config=copy.deepcopy(old['config']);config.update(experiment_id='group01_88_05_verified_native60',target_fps=60)
    config_path=PROJECT/'configs/experiments/group01_88_05_verified_native60.json'
    if config_path.exists():raise FileExistsError('Configuration exists')
    write(config_path,config)
    src=copy.deepcopy(old['source']);src.update(fps='60.0',original_cmu_fps='60.0',sha256=timing['derived_sha256'],
        duration_s=str(timing['corrected_duration_count_over_rate_s']),parent_official_sha256=timing['original_npz_sha256'],
        clock_provenance='evaluation/reports/cmu_88_05_timing_verified_v1.json')
    result=run(config_path,control,source_override=src,motion_override=source,allow_timing_conflict=False,progress_every=50)
    portable_export(control,result)
    with np.load(control/'trace.npz',allow_pickle=False) as z:trace={k:z[k].copy() for k in z.files}
    human_names=trace['human_joint_names'].tolist();indices=trace['source_frame_indices'];times=trace['timestamps_s']
    frames=[{n:(trace['human_positions_m'][i,j].copy(),trace['human_quaternions_wxyz'][i,j].copy()) for j,n in enumerate(human_names)} for i in range(len(indices))]
    mapping=PROJECT/old['ik_config_path'];spec=json.loads(mapping.read_text(encoding='utf-8'))
    candidate.mkdir(parents=True,exist_ok=False)
    altered=copy.deepcopy(spec)
    for table in ('ik_match_table1','ik_match_table2'):altered[table]['left_wrist_yaw_link'][2]*=.1
    write(candidate/'mapping.json',altered)
    def solver(path):
        params.IK_CONFIG_DICT['smplx']['unitree_g1']=path
        return GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=result['human_adapter']['height_proxy_m'],
            solver=config['solver'],damping=config['damping'],verbose=False,use_velocity_limit=False)
    with (candidate/'solver.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
        reverse=solver(mapping);initial=None
        for i in reversed(range(len(frames))):initial=reverse.retarget(copy.deepcopy(frames[i]),offset_to_ground=False)
        s=solver(candidate/'mapping.json');s.configuration.update(initial)
        posture=mink.PostureTask(s.model,cost=5.);q=[]
        for i,frame in enumerate(frames):
            if i:
                if i==1:s.tasks1.append(posture);s.tasks2.append(posture)
                posture.set_target(s.configuration.q.copy())
            q.append(s.retarget(copy.deepcopy(frame),offset_to_ground=False))
    q=np.stack(q)
    if not np.isfinite(q).all():raise ValueError('Nonfinite revision')
    model=s.model;data=mujoco.MjData(model);ids=[j for j in range(model.njnt) if model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
    limits=model.jnt_range[ids];limited=model.jnt_limited[ids].astype(bool)
    fk=[];rows=[];errors=[];wrist_errors=[]
    for i,frame in enumerate(frames):
        s.update_targets(copy.deepcopy(frame),offset_to_ground=False);data.qpos[:]=q[i];mujoco.mj_forward(model,data);fk.append(data.xpos.copy())
        rows.append({'frame':i,'source_frame':int(indices[i]),'absolute_c3d_frame':timing['c3d_absolute_frame_range'][0]+int(indices[i]),
            'time_s':float(times[i]),'root_z_m':float(q[i,2]),
            'joint_limit_violation_rad':float(np.maximum(np.maximum(limits[:,0]-q[i,7:],q[i,7:]-limits[:,1])[limited],0).max())})
        for table in ('ik_match_table1','ik_match_table2'):
            for body,entry in spec[table].items():
                name,pw,rw,_,_=entry;bid=model.body(body).id;pos,quat=s.scaled_human_data[name]
                pe=float(np.linalg.norm(data.xpos[bid]-pos));re=float(np.degrees((Rotation.from_quat(quat,scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude()))
                errors.append({'frame':i,'time_s':float(times[i]),'table':table,'robot_body':body,'human_joint':name,
                    'position_weight':pw,'orientation_weight':rw,'position_error_m':pe,'orientation_error_deg':re})
                if name=='left_wrist' and table=='ik_match_table2':wrist_errors.append(re)
    trace['qpos_wxyz']=q;trace['robot_positions_m']=np.stack(fk)
    np.savez_compressed(candidate/'trace.npz',**trace)
    with (candidate/'robot_motion.pkl').open('wb') as f:pickle.dump({'fps':60,'root_pos':q[:,:3],'root_rot':q[:,[4,5,6,3]],'dof_pos':q[:,7:],'local_body_pos':None,'link_body_list':None},f)
    write_csv(candidate/'frames.csv',rows);write_csv(candidate/'mapping_errors.csv',errors)
    step=np.degrees(np.abs(np.diff(q[:,7:],axis=0)));k,j=np.unravel_index(step.argmax(),step.shape)
    updated=copy.deepcopy(result)
    updated.update(status='timing_corrected_combined_revision_pending_review',quality_status='pending_review',
        metrics={'max_joint_step_deg':float(step.max()),'peak_joint':trace['robot_joint_names'].tolist()[j],
            'peak_source_pair':indices[k:k+2].tolist(),'intervals_ge_30deg':int((step>=30).any(axis=1).sum()),
            'max_root_step_m':float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).max()),
            'position_residual_mean_m':float(np.mean([r['position_error_m'] for r in errors if r['position_weight']])),
            'orientation_residual_mean_deg':float(np.mean([r['orientation_error_deg'] for r in errors if r['orientation_weight']])),
            'left_wrist_orientation_mean_deg':float(np.mean(wrist_errors)),
            'max_joint_limit_violation_rad':max(r['joint_limit_violation_rad'] for r in rows)})
    updated['time']['timing_status']='verified_original_c3d_60fps'
    updated['time']['clock_evidence_sha256']=sha(PROJECT/'evaluation/reports/cmu_88_05_timing_verified_v1.json')
    updated['profile']={'source_sampling':'All 149 original samples at verified 60 FPS; no stride decimation',
        'initialization':'Backward pass with original mapping, then forward',
        'left_wrist_orientation_cost_multiplier':.1,'previous_frame_posture_cost':5.,
        'posture_first_frame':'Not added; subsequent targets fixed throughout each frame',
        'interpretation':'Combined profile retested at corrected native sampling; not a single-factor causal attribution',
        'initial_qpos':initial.tolist()}
    updated['input_hashes'][str(Path(__file__).resolve().relative_to(PROJECT))]=sha(__file__)
    updated['input_hashes'][str((candidate/'mapping.json').relative_to(PROJECT))]=sha(candidate/'mapping.json')
    updated['limitations']+=['Clock verified only for 88_05; other conflicts remain independent',
        'Wrist orientation fidelity is deliberately traded for continuity; physical correctness unresolved',
        'Combined revision, not a validated final reference; no visualization/contact/collision/dynamics/training']
    write(candidate/'report.json',updated);portable_export(candidate,updated)
    category=json.loads((parent/'category.json').read_text(encoding='utf-8'))
    category.update(batch_id=candidate.name,quality_status='pending_review',timing_status='verified_original_c3d_60fps',
        project_source=str(source.relative_to(PROJECT)),parent_output_dir=str(parent.relative_to(PROJECT)))
    write(candidate/'category.json',category)
    write(candidate/'integrity.json',{p.name:sha(p) for p in candidate.iterdir() if p.is_file()})
    write(control/'clock_provenance.json',timing)
    write(control/'integrity.json',{p.name:sha(p) for p in control.iterdir() if p.is_file()})
    print(json.dumps({'control_metrics':result['metrics'],'candidate_metrics':updated['metrics'],'time':updated['time'],'candidate':str(candidate)},indent=2))


if __name__=='__main__':main()
