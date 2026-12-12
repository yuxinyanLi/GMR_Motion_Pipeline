"""Group 01 continuity control: add previous-frame posture regularization.

No post-filtering or clipping. First-frame solution remains identical. A single
posture cost is varied, and its target stays fixed throughout each frame's IK.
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
import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.smplx_adapter import load_human_frames


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    output=PROJECT/'evaluation/diagnostics/group01_continuity_v1'
    if output.exists():raise FileExistsError('Preserve previous evidence')
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    models=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    xml=PROJECT/models['robots']['unitree_g1']['mjcf'];params.ROBOT_XML_DICT['unitree_g1']=xml
    cases={}
    for mid in ('88_05','90_19'):
        folder=PROJECT/f'projects/01_run_up_backflip/outputs/unitree_g1/cmu_{mid}/run_20261212_projects_v1'
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        source=PROJECT/f'projects/01_run_up_backflip/motions/{mid}_stageii.npz'
        if sha(source)!=report['source']['sha256']:raise ValueError('Source changed')
        for path in (xml,PROJECT/report['ik_config_path'],PROJECT/'motion_pipeline/smplx_adapter.py',PROJECT/'third_party/GMR/general_motion_retargeting/motion_retarget.py'):
            if sha(path)!=report['input_hashes'][str(path.relative_to(PROJECT))]:raise ValueError('Prior input changed')
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            original=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s']
            names=z['robot_joint_names'].tolist();oldhuman=z['human_positions_m']
        frames,human,_,_,_,info=load_human_frames(source,models['smplx'],PROJECT,indices,16)
        if not np.array_equal(human,oldhuman):raise ValueError('Human FK changed')
        mapping=PROJECT/report['ik_config_path'];initial=None;expected=original
        if mid=='88_05':
            mapping=PROJECT/'evaluation/diagnostics/group01_wrist_weights_v1/left_wrist_rot_0.1.json'
            prior=json.loads((mapping.parent/'report.json').read_text(encoding='utf-8'))
            if sha(mapping)!=prior['versions']['0.1']['mapping_sha256']:raise ValueError('Wrist mapping changed')
            with np.load(PROJECT/'evaluation/diagnostics/group01_initialization_v1/comparison.npz',allow_pickle=False) as z:initial=z['backward_qpos_wxyz'][0].copy()
            with np.load(mapping.parent/'qpos_rot_0.1.npz',allow_pickle=False) as z:expected=z['qpos_wxyz']
        cfg=report['config'];case_dir=output/mid;case_dir.mkdir()
        spec=json.loads((PROJECT/report['ik_config_path']).read_text(encoding='utf-8'))
        def new_solver():
            params.IK_CONFIG_DICT['smplx']['unitree_g1']=mapping
            s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=info['height_proxy_m'],
                solver=cfg['solver'],damping=cfg['damping'],verbose=False,use_velocity_limit=cfg['use_velocity_limit'])
            if initial is not None:s.configuration.update(initial)
            return s
        variants={};all_q={}
        with (case_dir/'solver.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
            ref=new_solver();targets=[]
            for frame in frames:
                ref.update_targets(copy.deepcopy(frame),offset_to_ground=cfg['offset_to_ground']);targets.append(copy.deepcopy(ref.scaled_human_data))
            for cost in (0.,1.,5.):
                s=new_solver();posture=mink.PostureTask(s.model,cost=cost) if cost else None;values=[]
                for i,frame in enumerate(frames):
                    if posture is not None and i:
                        if i==1:s.tasks1.append(posture);s.tasks2.append(posture)
                        posture.set_target(s.configuration.q.copy())
                    values.append(s.retarget(copy.deepcopy(frame),offset_to_ground=cfg['offset_to_ground']))
                q=np.stack(values)
                if not np.isfinite(q).all():raise ValueError('Nonfinite qpos')
                if cost==0 and not np.array_equal(q,expected):raise ValueError('Control does not reproduce')
                if not np.array_equal(q[0],expected[0]):raise ValueError('First frame changed')
                all_q[str(cost)]=q
        model=ref.model;data=mujoco.MjData(model);ids=[j for j in range(model.njnt) if model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
        limits=model.jnt_range[ids];limited=model.jnt_limited[ids].astype(bool)
        for cost,q in all_q.items():
            positions=[];orientations=[];parts={body:{'p':[],'r':[]} for body in spec['ik_match_table2']}
            for i,target in enumerate(targets):
                data.qpos[:]=q[i];mujoco.mj_forward(model,data)
                for table in ('ik_match_table1','ik_match_table2'):
                    for body,entry in spec[table].items():
                        name,pw,rw,_,_=entry;bid=model.body(body).id
                        p=float(np.linalg.norm(data.xpos[bid]-target[name][0]))
                        r=float(np.degrees((Rotation.from_quat(target[name][1],scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude()))
                        if pw:positions.append(p)
                        if rw:orientations.append(r)
                        if table=='ik_match_table2':parts[body]['p'].append(p);parts[body]['r'].append(r)
            step=np.degrees(np.abs(np.diff(q[:,7:],axis=0)));k,j=np.unravel_index(step.argmax(),step.shape)
            variants[cost]={'max_joint_step_deg':float(step.max()),'peak_joint':names[j],'peak_source_pair':indices[k:k+2].tolist(),
                'intervals_ge_30deg':int((step>=30).any(axis=1).sum()),
                'max_limit_violation_rad':float(np.maximum(np.maximum(limits[:,0]-q[:,7:],q[:,7:]-limits[:,1])[:,limited],0).max()),
                'max_root_step_m':float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).max()),
                'position_residual_mean_m':float(np.mean(positions)),'orientation_residual_mean_deg':float(np.mean(orientations)),
                'per_body':{b:{'position_mean_m':float(np.mean(v['p'])),'position_p95_m':float(np.percentile(v['p'],95)),
                    'orientation_mean_deg':float(np.mean(v['r'])),'orientation_p95_deg':float(np.percentile(v['r'],95))} for b,v in parts.items()}}
            np.savez_compressed(case_dir/f'posture_{cost}.npz',qpos_wxyz=q,source_frame_indices=indices,timestamps_s=times,robot_joint_names=np.array(names))
        cases[mid]={'source_sha256':sha(source),'original_report_sha256':sha(folder/'report.json'),
            'mapping_path':str(mapping.relative_to(PROJECT)),'mapping_sha256':sha(mapping),
            'experiment_input_hashes':report['input_hashes'],'gmr_commit':report['gmr_commit'],'time':report['time'],
            'conventions':report['conventions'],'initial_qpos':initial.tolist() if initial is not None else 'upstream_default',
            'control_exactly_reproduced':True,'first_frame_unchanged':True,'variants':variants}
        print(json.dumps({mid:{c:{k:v for k,v in m.items() if k!='per_body'} for c,m in variants.items()}},indent=2),flush=True)
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'question':'Can previous-frame joint-posture regularization reduce remaining rapid changes without excessive tracking loss?',
        'hypothesis':'A fixed previous-output posture target during each frame discourages unnecessary reconfiguration; fidelity must be evaluated separately',
        'changed_factor':'PostureTask added to both IK stages after the unchanged first frame; cost varied 0,1,5',
        'posture_target':'Previous output qpos, fixed for all iterations and both stages of a frame; free root is excluded by Mink',
        'not_a_speed_bound':True,'code_sha256':sha(__file__),
        'posture_implementation_sha256':sha(PROJECT/'.venv-models/Lib/site-packages/mink/tasks/posture_task.py'),
        'environment':{p:importlib.metadata.version(p) for p in ('numpy','scipy','torch','mujoco','mink','smplx','daqp')},
        'cases':cases,'quality_status':'pending_review','limitations':['88_05 timing and semantic conflicts unresolved',
            'Regularization is not a hard speed bound or a physically validated controller',
            'Evaluate all variants against the same original targets, including downweighted wrists',
            'No source overwrite, no video, no contact/collision/dynamics/training approval']}
    result['output_hashes']={str(p.relative_to(output)):sha(p) for p in output.rglob('*.npz')}
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
