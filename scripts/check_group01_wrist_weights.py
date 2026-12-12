"""Group 01: isolate left-wrist orientation cost on CMU 88_05.

Keep the previous backward-derived initialization fixed, reproduce that control,
then change one factor (both left-wrist orientation costs by one multiplier).
Evaluate every version against the same original targets, including the wrist.
"""
import copy
from contextlib import redirect_stdout
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PROJECT/'third_party/GMR'))
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.smplx_adapter import load_human_frames


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    output=PROJECT/'evaluation/diagnostics/group01_wrist_weights_v1'
    if output.exists():raise FileExistsError('Preserve previous experiments')
    old=PROJECT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_88_05/run_20261212_projects_v1'
    prior=PROJECT/'evaluation/diagnostics/group01_initialization_v1'
    report=json.loads((old/'report.json').read_text(encoding='utf-8'))
    previous=json.loads((prior/'report.json').read_text(encoding='utf-8'))
    if sha(prior/'comparison.npz')!=previous['comparison_npz_sha256']:raise ValueError('Prior experiment changed')
    models=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    source=PROJECT/'projects/01_run_up_backflip/motions/88_05_stageii.npz'
    xml=PROJECT/models['robots']['unitree_g1']['mjcf'];mapping=PROJECT/report['ik_config_path']
    if sha(source)!=report['source']['sha256']:raise ValueError('Source changed')
    for path in (xml,mapping,PROJECT/'motion_pipeline/smplx_adapter.py',PROJECT/'third_party/GMR/general_motion_retargeting/motion_retarget.py'):
        if sha(path)!=report['input_hashes'][str(path.relative_to(PROJECT))]:raise ValueError('Model/mapping/code changed')
    with np.load(prior/'comparison.npz',allow_pickle=False) as z:
        initial=z['backward_qpos_wxyz'][0].copy();expected=z['new_initialization_qpos_wxyz'].copy()
        indices=z['source_frame_indices'];times=z['timestamps_s']
    with np.load(old/'trace.npz',allow_pickle=False) as z:
        joint_names=z['robot_joint_names'].tolist();human_names=z['human_joint_names'].tolist();parents=z['human_parents'][:22]
    torch.set_num_threads(2)
    frames,_,_,_,_,info=load_human_frames(source,models['smplx'],PROJECT,indices,16)
    base=json.loads(mapping.read_text(encoding='utf-8'));cfg=report['config']
    output.mkdir(parents=True,exist_ok=False)
    params.ROBOT_XML_DICT['unitree_g1']=xml
    def solver(path):
        params.IK_CONFIG_DICT['smplx']['unitree_g1']=path
        s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',
            actual_human_height=info['height_proxy_m'],solver=cfg['solver'],damping=cfg['damping'],
            verbose=False,use_velocity_limit=cfg['use_velocity_limit'])
        s.configuration.update(initial)
        return s
    with (output/'solver.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
        reference=solver(mapping)
        targets=[]
        for f in frames:
            reference.update_targets(copy.deepcopy(f),offset_to_ground=cfg['offset_to_ground'])
            targets.append(copy.deepcopy(reference.scaled_human_data))
        versions={}
        for multiplier in (1.,.1,.01):
            path=output/f'left_wrist_rot_{multiplier:g}.json';spec=copy.deepcopy(base)
            for table in ('ik_match_table1','ik_match_table2'):
                spec[table]['left_wrist_yaw_link'][2]*=multiplier
            path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
            s=solver(path);values=[]
            for f in frames:values.append(s.retarget(copy.deepcopy(f),offset_to_ground=cfg['offset_to_ground']))
            q=np.stack(values)
            if not np.isfinite(q).all():raise ValueError('Invalid result')
            if multiplier==1. and not np.array_equal(q,expected):raise ValueError('Initialization control does not reproduce')
            versions[str(multiplier)]=(q,sha(path))
    model=reference.model;data=mujoco.MjData(model)
    ids=[j for j in range(model.njnt) if model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
    limits=model.jnt_range[ids];limited=model.jnt_limited[ids].astype(bool)
    def metrics(q):
        step=np.degrees(np.abs(np.diff(q[:,7:],axis=0)));k,j=np.unravel_index(step.argmax(),step.shape)
        parts={name:{'position':[],'orientation':[]} for name in base['ik_match_table2']}
        total_position=[];total_orientation=[]
        for f,target in enumerate(targets):
            data.qpos[:]=q[f];mujoco.mj_forward(model,data)
            for table in ('ik_match_table1','ik_match_table2'):
                for body,entry in base[table].items():
                    h,pw,rw,_,_=entry;bid=model.body(body).id
                    pe=float(np.linalg.norm(data.xpos[bid]-target[h][0]))
                    re=float(np.degrees((Rotation.from_quat(target[h][1],scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude()))
                    if pw:total_position.append(pe)
                    if rw:total_orientation.append(re)
                    if table=='ik_match_table2':parts[body]['position'].append(pe);parts[body]['orientation'].append(re)
        return {'max_joint_step_deg':float(step.max()),'peak_joint':joint_names[j],
            'peak_source_pair':indices[k:k+2].tolist(),'intervals_ge_30deg':int((step>=30).any(axis=1).sum()),
            'max_limit_violation_rad':float(np.maximum(np.maximum(limits[:,0]-q[:,7:],q[:,7:]-limits[:,1])[:,limited],0).max()),
            'position_residual_mean_m':float(np.mean(total_position)),
            'orientation_residual_mean_deg':float(np.mean(total_orientation)),
            'max_root_step_m':float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).max()),
            'per_body':{body:{'position_mean_m':float(np.mean(v['position'])),'position_p95_m':float(np.percentile(v['position'],95)),
                'orientation_mean_deg':float(np.mean(v['orientation'])),'orientation_p95_deg':float(np.percentile(v['orientation'],95))} for body,v in parts.items()}}
    measurements={}
    for label,(q,h) in versions.items():
        measurements[label]=dict(metrics(q),mapping_sha256=h)
        np.savez_compressed(output/f'qpos_rot_{label}.npz',qpos_wxyz=q,timestamps_s=times,source_frame_indices=indices,robot_joint_names=np.array(joint_names))
    with np.load(source,allow_pickle=False) as z:
        rv=np.concatenate([z['root_orient'][:,None,:],z['pose_body'].reshape(-1,21,3)],axis=1).astype(np.float32)
    def world(i):
        local=Rotation.from_rotvec(rv[i]);out=[]
        for j,p in enumerate(parents):out.append(local[j] if p<0 else out[p]*local[j])
        return out
    def deg(a,b):return float(np.degrees((a.inv()*b).magnitude()))
    native=[];wrist=human_names.index('left_wrist');elbow=human_names.index('left_elbow')
    for a in range(58,64):
        b=a+1;wa,wb=world(a),world(b)
        native.append({'source_pair':[a,b],'forearm_world_step_deg':deg(wa[elbow],wb[elbow]),
            'wrist_world_step_deg':deg(wa[wrist],wb[wrist]),
            'wrist_relative_forearm_step_deg':deg(Rotation.from_rotvec(rv[a,wrist]),Rotation.from_rotvec(rv[b,wrist]))})
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'question':'Can reducing only the left-wrist orientation cost tame the abrupt input without transferring discontinuity to other joints?',
        'hypothesis':'The high-cost wrist orientation target drives rapid joint changes; reducing its cost may trade orientation accuracy for continuity',
        'changed_factor':'Both left-wrist orientation cost entries multiplied by the same scalar; fixed prior initialization',
        'control_exactly_reproduced':True,'source_sha256':sha(source),'original_report_sha256':sha(old/'report.json'),
        'prior_report_sha256':sha(prior/'report.json'),'initial_qpos':initial.tolist(),
        'experiment_input_hashes':report['input_hashes'],'gmr_commit':report['gmr_commit'],'code_sha256':sha(__file__),
        'environment':{p:importlib.metadata.version(p) for p in ('numpy','scipy','torch','mujoco','smplx','mink','daqp')},
        'time':report['time'],'conventions':report['conventions'],'native_input_check':native,'versions':measurements,
        'evaluation':'All variants evaluated against identical unmodified original targets and original task activation, including the downweighted wrist',
        'quality_status':'pending_review',
        'limitations':['No independent original optical observation or fitting-confidence verification',
            'Original 120/60 FPS conflict unresolved; compare angular steps rather than assert physical speeds',
            'Lower tracking error or smaller jumps alone do not establish contact/collision/dynamics quality',
            'No original data overwritten, no visualization, no training, no propagation to other motions']}
    result['output_hashes']={p.name:sha(p) for p in output.iterdir() if p.suffix in ('.json','.npz')}
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({label:{k:v for k,v in m.items() if k!='per_body'} for label,m in measurements.items()},indent=2))


if __name__=='__main__':main()
