"""Export the selected 90_19 numerical candidate; keep original runs intact."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'third_party/GMR'))
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def csv_out(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parent=PROJECT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_projects_v1'
    output=parent.parent/'run_20261212_group01_posture1'
    if output.exists():raise FileExistsError('Do not replace a candidate')
    case_root=PROJECT/'evaluation/diagnostics/group01_continuity_v1'
    trial=json.loads((case_root/'report.json').read_text(encoding='utf-8'));case=trial['cases']['90_19']
    qfile=case_root/'90_19/posture_1.0.npz'
    if sha(qfile)!=trial['output_hashes'][str(qfile.relative_to(case_root))]:raise ValueError('Trial changed')
    report=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    integrity=json.loads((parent/'integrity.json').read_text(encoding='utf-8'))
    if sha(parent/'trace.npz')!=integrity['trace.npz']:raise ValueError('Parent trace changed')
    with np.load(qfile,allow_pickle=False) as z:q=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s'];names=z['robot_joint_names']
    with np.load(parent/'trace.npz',allow_pickle=False) as z:trace={k:z[k].copy() for k in z.files}
    if not np.array_equal(indices,trace['source_frame_indices']) or not np.array_equal(times,trace['timestamps_s']):raise ValueError('Sampling changed')
    xml=PROJECT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml';mapping=PROJECT/report['ik_config_path']
    if sha(xml)!=report['input_hashes'][str(xml.relative_to(PROJECT))] or sha(mapping)!=case['mapping_sha256']:raise ValueError('Model/mapping changed')
    params.ROBOT_XML_DICT['unitree_g1']=xml;params.IK_CONFIG_DICT['smplx']['unitree_g1']=mapping
    s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=report['human_adapter']['height_proxy_m'],
        solver=report['config']['solver'],damping=report['config']['damping'],verbose=False,use_velocity_limit=False)
    model=s.model;data=mujoco.MjData(model);spec=json.loads(mapping.read_text(encoding='utf-8'))
    ids=[i for i in range(model.njnt) if model.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE];limits=model.jnt_range[ids];limited=model.jnt_limited[ids].astype(bool)
    frames=[];residuals=[];fk=[];human_names=trace['human_joint_names'].tolist()
    for i in range(len(q)):
        h={name:(trace['human_positions_m'][i,j].copy(),trace['human_quaternions_wxyz'][i,j].copy()) for j,name in enumerate(human_names)}
        s.update_targets(h,offset_to_ground=False);s.configuration.update(q[i]);data.qpos[:]=q[i];mujoco.mj_forward(model,data);fk.append(data.xpos.copy())
        violation=float(np.maximum(np.maximum(limits[:,0]-q[i,7:],q[i,7:]-limits[:,1])[limited],0).max())
        frames.append({'frame':i,'source_frame':int(indices[i]),'time_s':float(times[i]),'root_z_m':float(q[i,2]),
            'joint_limit_violation_rad':violation,'original_task1_error_mixed_units':float(s.error1()),
            'original_task2_error_mixed_units':float(s.error2()),
            'previous_frame_joint_change_norm_rad':float(np.linalg.norm(q[i,7:]-q[i-1,7:])) if i else 0.})
        for table in ('ik_match_table1','ik_match_table2'):
            for body,entry in spec[table].items():
                name,pw,rw,_,_=entry;bid=model.body(body).id;pos,quat=s.scaled_human_data[name]
                residuals.append({'frame':i,'time_s':float(times[i]),'table':table,'robot_body':body,'human_joint':name,
                    'position_weight':pw,'orientation_weight':rw,'position_error_m':float(np.linalg.norm(data.xpos[bid]-pos)),
                    'orientation_error_deg':float(np.degrees((Rotation.from_quat(quat,scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude()))})
    output.mkdir(parents=True,exist_ok=False)
    trace['qpos_wxyz']=q;trace['robot_positions_m']=np.stack(fk)
    np.savez_compressed(output/'trace.npz',**trace)
    np.savez_compressed(output/'robot_motion.npz',fps=np.array(60),timestamps_s=times,source_frame_indices=indices,
        qpos_wxyz=q,root_pos=q[:,:3],root_quat_wxyz=q[:,3:7],root_quat_xyzw=q[:,[4,5,6,3]],dof_pos=q[:,7:],joint_names=names)
    with (output/'robot_motion.pkl').open('wb') as f:pickle.dump({'fps':60,'root_pos':q[:,:3],'root_rot':q[:,[4,5,6,3]],'dof_pos':q[:,7:],'local_body_pos':None,'link_body_list':None},f)
    csv_out(output/'frames.csv',frames);csv_out(output/'mapping_errors.csv',residuals)
    profile={'posture_cost':1.,'posture_target':'Previous output joints, fixed during all IK iterations; free root excluded',
        'first_frame':'Original unchanged IK result; posture task begins at second frame',
        'parent_output_dir':str(parent.relative_to(PROJECT)),'trial_report':str((case_root/'report.json').relative_to(PROJECT)),
        'trial_report_sha256':sha(case_root/'report.json'),'selected_qpos_sha256':sha(qfile),
        'selection':'Lowest tested nonzero posture cost; smaller joint steps with limited mean tracking change; not quality acceptance'}
    write(output/'profile.json',profile)
    updated=copy.deepcopy(report)
    updated.update(status='numerical_revision_candidate_pending_review',quality_status='pending_review',
        parent_output_dir=str(parent.relative_to(PROJECT)),parameter_overrides=profile,
        metrics=case['variants']['1.0'],environment=trial['environment'])
    updated['config']=dict(report['config'],experiment_id='group01_90_19_posture1',posture_cost=1.)
    updated['parent_input_hashes']=updated.pop('input_hashes')
    updated['input_hashes']={str(p.relative_to(PROJECT)):sha(p) for p in (xml,mapping,output/'profile.json',
        PROJECT/'scripts/check_group01_continuity.py',Path(__file__).resolve())}
    updated['limitations']+=['Numerical candidate only; original label, contact/collision and dynamics review remains pending',
        'frames.csv task errors evaluate original tracking tasks; posture change is reported separately',
        'No visualization generated; not propagated to other category copies']
    write(output/'report.json',updated)
    category=json.loads((parent/'category.json').read_text(encoding='utf-8'))
    category.update(batch_id=output.name,quality_status='pending_review',parent_output_dir=str(parent.relative_to(PROJECT)))
    write(output/'category.json',category)
    write(output/'integrity.json',{p.name:sha(p) for p in output.iterdir() if p.is_file()})
    print(json.dumps({'output':str(output),'frames':len(q),'status':updated['status']}))


if __name__=='__main__':main()
