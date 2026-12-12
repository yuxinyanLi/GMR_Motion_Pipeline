"""Single-factor initialization experiment for the first category's CMU 88_05.

Reproduce the saved baseline, initialize from an offline backward pass, then
run forward again. Source sampling, mapping and all solver settings stay fixed.
No video generation, filtering, training or replacement of existing outputs.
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
import torch
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.smplx_adapter import load_human_frames


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    output=PROJECT/'evaluation/diagnostics/group01_initialization_v1'
    if output.exists():raise FileExistsError('Preserve this experiment; create a new version')
    folder=PROJECT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_88_05/run_20261212_projects_v1'
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    models=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    source=PROJECT/'projects/01_run_up_backflip/motions/88_05_stageii.npz'
    xml=PROJECT/models['robots']['unitree_g1']['mjcf'];ik=PROJECT/report['ik_config_path']
    for path in (xml,ik,PROJECT/'motion_pipeline/smplx_adapter.py',PROJECT/'third_party/GMR/general_motion_retargeting/motion_retarget.py'):
        if sha(path)!=report['input_hashes'][str(path.relative_to(PROJECT))]:raise ValueError('Original experiment inputs changed')
    if sha(source)!=report['source']['sha256']:raise ValueError('Source changed')
    with np.load(folder/'trace.npz',allow_pickle=False) as z:
        original=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s']
        old_human=z['human_positions_m'];joint_names=z['robot_joint_names'].tolist()
    integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
    if sha(folder/'trace.npz')!=integrity['trace.npz']:raise ValueError('Trace integrity failed')
    torch.set_num_threads(2)
    frames,human,_,_,_,info=load_human_frames(source,models['smplx'],PROJECT,indices,16)
    if not np.array_equal(human,old_human):raise ValueError('Human FK differs from original run')
    params.ROBOT_XML_DICT['unitree_g1']=xml;params.IK_CONFIG_DICT['smplx']['unitree_g1']=ik
    cfg=report['config']
    def new_solver():
        return GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',
            actual_human_height=info['height_proxy_m'],solver=cfg['solver'],damping=cfg['damping'],
            verbose=False,use_velocity_limit=cfg['use_velocity_limit'])
    output.mkdir(parents=True,exist_ok=False)
    def solve(solver,order):
        values=np.empty_like(original)
        for i in order:values[i]=solver.retarget(copy.deepcopy(frames[i]),offset_to_ground=cfg['offset_to_ground'])
        if not np.isfinite(values).all():raise ValueError('Nonfinite result')
        return values
    with (output/'solver.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
        control_solver=new_solver();control=solve(control_solver,range(len(frames)))
        if not np.array_equal(control,original):raise ValueError('Baseline did not reproduce exactly; do not interpret intervention')
        backward_solver=new_solver();backward=solve(backward_solver,reversed(range(len(frames))))
        forward_solver=new_solver();forward_solver.configuration.update(backward[0])
        corrected=solve(forward_solver,range(len(frames)))
    model=forward_solver.model;data=mujoco.MjData(model)
    ids=[j for j in range(model.njnt) if model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE]
    limits=model.jnt_range[ids];limited=model.jnt_limited[ids].astype(bool)
    mapping=json.loads(ik.read_text(encoding='utf-8'))
    def metrics(values):
        steps=np.degrees(np.abs(np.diff(values[:,7:],axis=0)))
        k,j=np.unravel_index(steps.argmax(),steps.shape)
        errors=[]
        # Targets depend only on the fixed human input, not the qpos used for FK.
        for f,frame in enumerate(frames):
            forward_solver.update_targets(copy.deepcopy(frame),offset_to_ground=cfg['offset_to_ground'])
            data.qpos[:]=values[f];mujoco.mj_forward(model,data)
            targets=forward_solver.scaled_human_data
            pos=[];rot=[]
            from scipy.spatial.transform import Rotation
            for table in ('ik_match_table1','ik_match_table2'):
                for robot_body,entry in mapping[table].items():
                    name,pw,rw,_,_=entry;bid=model.body(robot_body).id
                    if pw:pos.append(float(np.linalg.norm(data.xpos[bid]-targets[name][0])))
                    if rw:rot.append(float(np.degrees((Rotation.from_quat(targets[name][1],scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude())))
            errors.append((float(np.mean(pos)),float(np.mean(rot))))
        return {'max_joint_step_deg':float(steps.max()),'peak_joint':joint_names[j],
            'peak_output_pair':[int(k),int(k+1)],'peak_source_pair':indices[k:k+2].tolist(),
            'max_joint_velocity_rad_s':float(np.max(np.abs(np.diff(values[:,7:],axis=0)/np.diff(times)[:,None]))),
            'intervals_ge_30deg':int((steps>=30).any(axis=1).sum()),
            'max_limit_violation_rad':float(np.maximum(np.maximum(limits[:,0]-values[:,7:],values[:,7:]-limits[:,1])[:,limited],0).max()),
            'position_residual_mean_m':float(np.mean([x[0] for x in errors])),
            'orientation_residual_mean_deg':float(np.mean([x[1] for x in errors]))}
    result={'question':'Does changing only the initial qpos reduce the constraint-bound shoulder jump?',
        'hypothesis':'The original forward warm-start trajectory is trapped in a poor constrained solution; a data-derived initial pose can improve it',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),'source_motion':'cmu:88_05',
        'source_sha256':sha(source),'original_trace_sha256':sha(folder/'trace.npz'),
        'original_report_sha256':sha(folder/'report.json'),'code_sha256':sha(__file__),
        'experiment_input_hashes':report['input_hashes'],'gmr_commit':report['gmr_commit'],
        'environment':{p:importlib.metadata.version(p) for p in ('numpy','torch','smplx','mujoco','mink','qpsolvers','daqp')},
        'time':report['time'],'conventions':report['conventions'],
        'control_exactly_reproduced':True,'changed_factor':'Initial qpos of the forward solver only',
        'initial_pose_method':'Backward pass from final sampled human frame to first, then use its first-frame qpos as forward initialization',
        'baseline':metrics(control),'new_initialization':metrics(corrected),
        'quality_status':'pending_review',
        'limitations':['120/60 FPS conflict unresolved: compare angular steps rather than assuming physical speeds',
            'Backward-pass initialization is an offline data-dependent procedure, not a universal remedy',
            'No label, contact, collision, dynamics, training or hardware acceptance',
            'Only this source is tested; no propagation to other category copies',
            'No visualization produced and no original data overwritten']}
    np.savez_compressed(output/'comparison.npz',baseline_qpos_wxyz=control,backward_qpos_wxyz=backward,
        new_initialization_qpos_wxyz=corrected,source_frame_indices=indices,timestamps_s=times)
    result['comparison_npz_sha256']=sha(output/'comparison.npz')
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('control_exactly_reproduced','baseline','new_initialization')},indent=2))


if __name__=='__main__':main()
