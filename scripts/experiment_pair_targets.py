"""Only CMU 88_05 and 90_19: fixed-control target-cost experiments.

88_05 varies only left-wrist orientation cost relative to its current revision.
90_19 varies only both wrist position costs. All variants are evaluated against
the SAME unmodified target positions/orientations, including downweighted tasks.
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
sys.path.insert(0,str(PROJECT/'third_party/GMR'))
import mink,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    output=PROJECT/'evaluation/diagnostics/pair_target_costs_v1'
    if output.exists():raise FileExistsError('Preserve previous experiments')
    output.mkdir(parents=True,exist_ok=False)
    xml=PROJECT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml';params.ROBOT_XML_DICT['unitree_g1']=xml
    cases={}
    settings=[('88_05','run_20261212_group01_native60_candidate',5.,(1.,3.,5.,10.)),
              ('90_19','run_20261212_group01_posture1',1.,(1.,2.,4.))]
    for mid,run,posture_cost,factors in settings:
        folder=PROJECT/f'projects/01_run_up_backflip/outputs/unitree_g1/cmu_{mid}/{run}'
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
        for n in ('report.json','trace.npz'):
            if sha(folder/n)!=integrity[n]:raise ValueError('Revision input changed')
        mapping=folder/'mapping.json' if mid=='88_05' else PROJECT/report['ik_config_path']
        base=json.loads(mapping.read_text(encoding='utf-8'))
        initial=np.array(report['profile']['initial_qpos']) if mid=='88_05' else None
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            expected=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s'];names=z['robot_joint_names'].tolist()
            hp=z['human_positions_m'];hq=z['human_quaternions_wxyz'];hn=z['human_joint_names'].tolist()
        frames=[{n:(hp[i,j].copy(),hq[i,j].copy()) for j,n in enumerate(hn)} for i in range(len(expected))]
        case_dir=output/mid;case_dir.mkdir()
        def new_solver(path):
            params.IK_CONFIG_DICT['smplx']['unitree_g1']=path
            s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=report['human_adapter']['height_proxy_m'],
                solver=report['config']['solver'],damping=report['config']['damping'],verbose=False,use_velocity_limit=False)
            if initial is not None:s.configuration.update(initial)
            return s
        variants={};qposes={}
        with (case_dir/'solver.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
            ref=new_solver(mapping);targets=[]
            for f in frames:
                ref.update_targets(copy.deepcopy(f),offset_to_ground=False);targets.append(copy.deepcopy(ref.scaled_human_data))
            for factor in factors:
                spec=copy.deepcopy(base)
                for table in ('ik_match_table1','ik_match_table2'):
                    if mid=='88_05':spec[table]['left_wrist_yaw_link'][2]*=factor
                    else:
                        for wrist in ('left_wrist_yaw_link','right_wrist_yaw_link'):spec[table][wrist][1]*=factor
                path=case_dir/f'factor_{factor:g}.json';path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
                s=new_solver(path);posture=mink.PostureTask(s.model,cost=posture_cost);values=[]
                for i,f in enumerate(frames):
                    if i:
                        if i==1:s.tasks1.append(posture);s.tasks2.append(posture)
                        posture.set_target(s.configuration.q.copy())
                    values.append(s.retarget(copy.deepcopy(f),offset_to_ground=False))
                q=np.stack(values)
                if factor==1. and not np.array_equal(q,expected):raise ValueError(f'{mid}: control failed reproduction')
                if not np.isfinite(q).all():raise ValueError('Nonfinite result')
                qposes[str(factor)]=q
        model=ref.model;data=mujoco.MjData(model);ids=[i for i in range(model.njnt) if model.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
        limits=model.jnt_range[ids];limited=model.jnt_limited[ids].astype(bool)
        for factor,q in qposes.items():
            parts={b:{'p':[],'r':[]} for b in base['ik_match_table2']}
            for i,target in enumerate(targets):
                data.qpos[:]=q[i];mujoco.mj_forward(model,data)
                for b,e in base['ik_match_table2'].items():
                    name=e[0];bid=model.body(b).id;pos,quat=target[name]
                    parts[b]['p'].append(float(np.linalg.norm(data.xpos[bid]-pos)))
                    parts[b]['r'].append(float(np.degrees((Rotation.from_quat(quat,scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude())))
            step=np.degrees(np.abs(np.diff(q[:,7:],axis=0)));k,j=np.unravel_index(step.argmax(),step.shape)
            variants[factor]={'max_joint_step_deg':float(step.max()),'peak_joint':names[j],'peak_source_pair':indices[k:k+2].tolist(),
                'intervals_ge_30deg':int((step>=30).any(axis=1).sum()),'max_root_step_m':float(np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1).max()),
                'max_limit_violation_rad':float(np.maximum(np.maximum(limits[:,0]-q[:,7:],q[:,7:]-limits[:,1])[:,limited],0).max()),
                'per_body':{b:{'position_mean_m':float(np.mean(v['p'])),'position_p95_m':float(np.percentile(v['p'],95)),
                    'orientation_mean_deg':float(np.mean(v['r'])),'orientation_p95_deg':float(np.percentile(v['r'],95))} for b,v in parts.items()}}
            np.savez_compressed(case_dir/f'factor_{factor}.npz',qpos_wxyz=q,source_frame_indices=indices,timestamps_s=times,robot_joint_names=np.array(names))
        cases[mid]={'run':str(folder.relative_to(PROJECT)),'source_sha256':report['source']['sha256'],
            'report_sha256':sha(folder/'report.json'),'trace_sha256':sha(folder/'trace.npz'),'mapping_sha256':sha(mapping),
            'initial_qpos':initial.tolist() if initial is not None else 'upstream_default','posture_cost':posture_cost,
            'control_exactly_reproduced':True,'time':report['time'],'conventions':report['conventions'],
            'gmr_commit':report['gmr_commit'],'parent_input_hashes':report.get('parent_input_hashes',{}),
            'input_hashes':report['input_hashes'],'factor_definition':'Left wrist orientation relative to current .1 profile' if mid=='88_05' else 'Both wrist position costs relative to original',
            'variants':variants}
        print(mid,json.dumps({f:{'max_step':v['max_joint_step_deg'],'left_wrist':v['per_body']['left_wrist_yaw_link'],'right_wrist':v['per_body']['right_wrist_yaw_link']} for f,v in variants.items()},indent=2),flush=True)
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'question':'Recover wrist orientation fidelity on 88_05 and improve hand target positions on 90_19 without reintroducing discontinuity',
        'hypothesis':'Each task-cost factor can change the position/orientation/continuity compromise; improvements must be checked across the whole body',
        'code_sha256':sha(__file__),'cases':cases,'quality_status':'pending_review',
        'environment':{p:importlib.metadata.version(p) for p in ('numpy','scipy','mujoco','mink','daqp')},
        'output_hashes':{str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.suffix in ('.npz','.json')},
        'limitations':['No original wrist-fit truth established; cost tuning does not establish correct human input',
            'No semantic, contact, collision or dynamics acceptance; no other motions processed',
            'No original data overwritten and no visualization generated']}
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
