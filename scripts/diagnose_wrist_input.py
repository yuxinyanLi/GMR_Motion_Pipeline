"""Q001 step 1: compare original human wrist orientation with saved G1 FK.

Read-only diagnosis of CMU 90_08. No new IK, filtering or training.
Reconstructs 22 body-joint global orientations from the original parameters,
using the saved SMPL-X parent chain and the adapter's float32 input convention.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def angle(a,b):
    return float(np.degrees((a.inv()*b).magnitude()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=PROJECT/'projects/05_side_flip/outputs/unitree_g1/cmu_90_08/run_20261212_projects_v1')
    parser.add_argument('--output',type=Path,default=PROJECT/'evaluation/diagnostics/q001_wrist_input_step01')
    args=parser.parse_args()
    folder=args.run.resolve()
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    if report['source']['motion_id']!='cmu:90_08':
        raise ValueError('This first diagnostic lesson is specifically CMU 90_08')
    source=Path(report['source_path'])
    models=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    xml=PROJECT/models['robots']['unitree_g1']['mjcf']
    mapping=PROJECT/report['ik_config_path']
    upstream=PROJECT/'third_party/GMR/general_motion_retargeting/motion_retarget.py'
    adapter=PROJECT/'motion_pipeline/smplx_adapter.py'
    for path in (xml,mapping,upstream,adapter):
        if sha(path)!=report['input_hashes'][str(path.relative_to(PROJECT))]:
            raise ValueError(f'Experiment input changed: {path}')
    if sha(source)!=report['source']['sha256']:
        raise ValueError('Source hash changed')
    integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
    for name in ('trace.npz','report.json','mapping_errors.csv'):
        if sha(folder/name)!=integrity[name]:
            raise ValueError(f'Saved result changed: {name}')
    with np.load(folder/'trace.npz',allow_pickle=False) as z:
        trace={k:z[k].copy() for k in z.files}
    with np.load(source,allow_pickle=False) as z:
        rotvec=np.concatenate([z['root_orient'][:,None,:],z['pose_body'].reshape(-1,21,3)],axis=1).astype(np.float32)
        source_fps=float(z['mocap_frame_rate'])
    names=trace['human_joint_names'].tolist()[:22]
    parents=trace['human_parents'][:22]
    wrist=names.index('right_wrist')
    if not all(p<j for j,p in enumerate(parents)):
        raise ValueError('Body parent chain is not ordered')
    world_cache={}
    def world(frame):
        if frame not in world_cache:
            local=Rotation.from_rotvec(rotvec[frame]); result=[]
            for j,parent in enumerate(parents):
                result.append(local[j] if parent<0 else result[parent]*local[j])
            world_cache[frame]=result
        return world_cache[frame]
    model=mujoco.MjModel.from_xml_path(str(xml)); data=mujoco.MjData(model)
    body_id=model.body('right_wrist_yaw_link').id
    joint=trace['robot_joint_names'].tolist().index('right_wrist_yaw_joint')
    q=trace['qpos_wxyz']; t=trace['timestamps_s']; indices=trace['source_frame_indices']
    peak=int(np.argmax(np.abs(np.diff(q[:,joint+7])/np.diff(t)))+1)
    if list(indices[peak-1:peak+1])!=[196,198]:
        raise ValueError('Expected diagnostic frame pair changed')
    map_spec=json.loads(mapping.read_text(encoding='utf-8'))
    offsets=[]
    for table in ('ik_match_table1','ik_match_table2'):
        entry=map_spec[table]['right_wrist_yaw_link']
        if entry[0]!='right_wrist': raise ValueError('Wrist correspondence changed')
        offsets.append(Rotation.from_quat(entry[4],scalar_first=True))
    if angle(*offsets)>1e-10:
        raise ValueError('The two tables use different wrist orientation targets')
    rows=[]; max_human_difference=0.; max_robot_difference=0.; max_target_invariance_error=0.
    for frame in range(peak-4,peak+3):
        previous=frame-1
        human=[]; robot=[]; target=[]
        for i in (previous,frame):
            s=int(indices[i]); human.append(world(s)[wrist])
            stored=Rotation.from_quat(trace['human_quaternions_wxyz'][i,wrist],scalar_first=True)
            max_human_difference=max(max_human_difference,angle(human[-1],stored))
            target.append(human[-1]*offsets[0])
            data.qpos[:]=q[i]; mujoco.mj_forward(model,data)
            max_robot_difference=max(max_robot_difference,float(np.max(np.abs(data.xpos-trace['robot_positions_m'][i]))))
            robot.append(Rotation.from_matrix(data.xmat[body_id].reshape(3,3)))
        human_step=angle(*human); target_step=angle(*target)
        max_target_invariance_error=max(max_target_invariance_error,abs(human_step-target_step))
        rows.append({'previous_output_frame':previous,'output_frame':frame,
            'previous_source_frame':int(indices[previous]),'source_frame':int(indices[frame]),
            'dt_s':float(t[frame]-t[previous]),'human_world_rotation_step_deg':human_step,
            'target_world_rotation_step_deg':target_step,'robot_world_rotation_step_deg':angle(*robot),
            'robot_local_wrist_yaw_step_deg':float(np.degrees(q[frame,joint+7]-q[previous,joint+7])),
            'robot_local_wrist_yaw_velocity_rad_s':float((q[frame,joint+7]-q[previous,joint+7])/(t[frame]-t[previous]))})
    native=[]
    for i in range(193,201):
        native.append({'previous_source_frame':i-1,'source_frame':i,'dt_s':1/source_fps,
            'human_world_rotation_step_deg':angle(world(i-1)[wrist],world(i)[wrist]),
            'human_local_wrist_rotation_step_deg':angle(Rotation.from_rotvec(rotvec[i-1,wrist]),Rotation.from_rotvec(rotvec[i,wrist]))})
    residuals=[]
    with (folder/'mapping_errors.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['human_joint']=='right_wrist' and int(row['frame']) in (peak-1,peak):
                residuals.append(row)
    if max_human_difference>1e-9 or max_robot_difference>1e-9 or max_target_invariance_error>1e-9:
        raise ValueError('Diagnostic reconstruction does not match the recorded experiment')
    focus=next(r for r in rows if r['output_frame']==peak)
    result={'issue_id':'Q001','step':'01_compare_input_and_output','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'question':'Does the original human input already contain rapid wrist orientation changes at the G1 velocity peak?',
        'hypothesis':'If original native-rate FK contains the rapid changes and reproduces the stored FK, the observed input change is not introduced solely by IK or by skipping the intervening frame',
        'run_dir':folder.relative_to(PROJECT).as_posix(),'source_motion_id':report['source']['motion_id'],
        'source_path':str(source),'source_sha256':sha(source),'gmr_commit':report['gmr_commit'],
        'current_project_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT,text=True).strip(),
        'experiment_input_hashes':report['input_hashes'],
        'diagnostic_input_hashes':{str(p.relative_to(PROJECT)):sha(p) for p in (folder/'trace.npz',folder/'report.json',folder/'mapping_errors.csv',Path(__file__).resolve())},
        'environment':{p:importlib.metadata.version(p) for p in ('numpy','scipy','mujoco')},
        'timing':report['time'],'focus':focus,'native_steps':native,'mapping_residuals_at_focus':residuals,
        'checks':{'max_human_raw_vs_saved_orientation_difference_deg':max_human_difference,
            'max_robot_fk_difference_m':max_robot_difference,
            'max_constant_orientation_offset_step_difference_deg':max_target_invariance_error},
        'conventions':{'rotation_distance':'Shortest SO(3) relative rotation angle, degrees; not subtraction of quaternion/Euler components',
            'human_input':'Root and body rotvec cast to float32, matching the saved adapter; first 22 joints use the saved SMPL-X parent chain',
            'robot_body':'right_wrist_yaw_link, world orientation from G1 FK',
            'local_robot_joint':'right_wrist_yaw_joint, direct bounded scalar joint difference; not the same quantity as world rotation distance',
            'target':'Human global orientation postmultiplied by the unchanged mapping offset; position scaling does not rotate orientations'},
        'conclusion':'Rapid wrist orientation changes already exist in original body parameters at native sampling and are followed closely by the saved G1 world orientation. This does not establish that the human fit is physically correct or rule out IK amplification.',
        'new_ik':False,'motion_modified':False,'quality_status':'pending_review',
        'limitations':['Only CMU 90_08 right wrist near this peak is inspected',
            'No original optical evidence or fitting confidence has been checked',
            'Metadata FPS is used provisionally despite agreement between sources',
            'No hardware speed threshold, contact, collision or controlled dynamics validation',
            'First 22 orientation-chain reproduction does not validate all SMPL-X surface positions or hand fits']}
    args.output.mkdir(parents=True,exist_ok=False)
    for name,values in (('comparison.csv',rows),('native_steps.csv',native)):
        with (args.output/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    (args.output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(args.output),'focus':focus,'checks':result['checks']},indent=2))


if __name__=='__main__': main()
