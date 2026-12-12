"""Locate baseline discontinuities and archive inspectable experimental inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    a=p.parse_args()
    report=json.loads((a.run/'report.json').read_text(encoding='utf-8'))
    with np.load(a.run/'trace.npz',allow_pickle=False) as z:
        q=z['qpos_wxyz'];t=z['timestamps_s'];indices=z['source_frame_indices']
        names=z['robot_joint_names'];human_names=z['human_joint_names'];human_q=z['human_quaternions_wxyz']
    velocity=np.diff(q[:,7:],axis=0)/np.diff(t)[:,None]
    frame,joint=np.unravel_index(np.abs(velocity).argmax(),velocity.shape)
    peak={'joint':str(names[joint]),'output_frames':[int(frame),int(frame+1)],
          'source_frames':[int(indices[frame]),int(indices[frame+1])],
          'times_s':[float(t[frame]),float(t[frame+1])],
          'velocity_rad_s':float(velocity[frame,joint]),
          'angle_step_deg':float(np.degrees(q[frame+1,joint+7]-q[frame,joint+7]))}
    mapping=json.loads((PROJECT/report.get('ik_config_path','configs/retargeting/smplx_to_g1.json')).read_text(encoding='utf-8'))
    candidate_body=peak['joint'].removesuffix('_joint')+'_link'
    entry=mapping['ik_match_table2'].get(candidate_body)
    if entry and entry[0] in human_names:
        j=list(human_names).index(entry[0])
        rotations=Rotation.from_quat(human_q[[frame,frame+1],j],scalar_first=True)
        peak['human_joint']=entry[0]
        peak['human_global_orientation_step_deg']=float(np.degrees((rotations[0].inv()*rotations[1]).magnitude()))
        # Inspect native 120 Hz body rotations without fitting or smoothing them.
        with np.load(report['source_path'],allow_pickle=False) as source:
            local=np.concatenate([source['root_orient'][:,None,:],source['pose_body'].reshape(-1,21,3)],axis=1)
        if j<local.shape[1]:
            with np.load(a.run/'trace.npz',allow_pickle=False) as trace:
                parents=trace['human_parents']
                peak['human_joint_position_step_m']=float(np.linalg.norm(trace['human_positions_m'][frame+1,j]-trace['human_positions_m'][frame,j]))
                if 'wrist' in entry[0]:
                    peak['human_wrist_position_step_m']=peak['human_joint_position_step_m']
            native=[]
            for source_index in range(int(indices[frame]),int(indices[frame+1])+1):
                world=[]
                for k in range(j+1):
                    rotation=Rotation.from_rotvec(local[source_index,k])
                    world.append(rotation if parents[k]<0 else world[parents[k]]*rotation)
                native.append(world[j])
            peak['native_human_rotation_steps_deg']=[float(np.degrees((native[k].inv()*native[k+1]).magnitude())) for k in range(len(native)-1)]
            peak['native_source_fps']=report['time']['source_fps']
    with (a.run/'mapping_errors.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    per_body=[]
    for body in sorted({row['robot_body'] for row in rows}):
        values=[float(row['position_error_m']) for row in rows if row['robot_body']==body and float(row['position_weight'])>0]
        if values:per_body.append({'robot_body':body,'mean_position_error_m':float(np.mean(values)),
                                    'max_position_error_m':float(np.max(values))})
    with (a.run/'joint_velocities.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['from_time_s','to_time_s',*names])
        for i,row in enumerate(velocity):writer.writerow([t[i],t[i+1],*row])
    snapshot=a.run/'input_snapshot'
    for relative,digest in report['input_hashes'].items():
        source=PROJECT/relative
        if source.suffix=='.pkl':continue  # Licensed body model remains referenced by hash, not duplicated.
        target=snapshot/relative
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==digest:
            continue
        if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Input changed since the run; cannot snapshot as original: {source}')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    for relative in ('third_party/GMR/LICENSE','third_party/GMR/assets/unitree_g1/LICENSE'):
        source=PROJECT/relative
        if source.is_file():
            target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    result={'peak_joint_velocity':peak,'body_position_residuals':per_body,
        'observations':['No joint-limit violation does not imply temporal smoothness',
            'Compare the measured source-body rotation at the peak before assigning the event to IK or input motion',
            'A 3D human orientation angle and a single robot joint angle are different metrics, not a causal equivalence'],
        'hypotheses_not_yet_verified':['Real wrist movement versus source fitting noise needs motion review',
            'Wrist orientation costs may transmit source rotation variability',
            'IK redundancy and sampling may additionally affect robot joint coordinates'],
        'next_control':'Review native wrist rotations first; then change only wrist orientation costs, keeping source, timestamps and all other settings fixed',
        'not_tested':['foot sliding','self collision','physical tracking','real hardware'],
        'analysis_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (a.run/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(peak,indent=2))


if __name__=='__main__':main()
