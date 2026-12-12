"""Q001 step 2: a magnified before/after wrist case and local human check."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def angle(a,b):return float(np.degrees((a.inv()*b).magnitude()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=PROJECT/'evaluation/diagnostics/q001_wrist_case_step02')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Preserve previous evidence; choose a new output')
    folder=PROJECT/'projects/05_side_flip/outputs/unitree_g1/cmu_90_08/run_20261212_projects_v1'
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    with np.load(folder/'trace.npz',allow_pickle=False) as z:
        q=z['qpos_wxyz'];names=z['human_joint_names'].tolist();parents=z['human_parents'][:22]
        times=z['timestamps_s'];source_indices=z['source_frame_indices'];saved_human=z['human_quaternions_wxyz']
    source=Path(report['source_path'])
    with np.load(source,allow_pickle=False) as z:
        rv=np.concatenate([z['root_orient'][:,None,:],z['pose_body'].reshape(-1,21,3)],axis=1).astype(np.float32)
    xml=PROJECT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'
    integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
    for name in ('trace.npz','report.json'):
        if sha(folder/name)!=integrity[name]:raise ValueError('Saved experiment changed')
    if sha(source)!=report['source']['sha256'] or sha(xml)!=report['input_hashes'][str(xml.relative_to(PROJECT))]:
        raise ValueError('Source/model changed')
    def world(f):
        local=Rotation.from_rotvec(rv[f]);result=[]
        for j,parent in enumerate(parents):result.append(local[j] if parent<0 else result[parent]*local[j])
        return result
    wrist=names.index('right_wrist');elbow=names.index('right_elbow')
    if names[int(parents[wrist])]!='right_elbow':raise ValueError('Unexpected wrist parent')
    transitions=[]
    for a,b in ((196,197),(197,198),(196,198)):
        wa,wb=world(a),world(b)
        transitions.append({'source_pair':[a,b],
            'pelvis_world_step_deg':angle(wa[0],wb[0]),
            'forearm_frame_world_step_deg':angle(wa[elbow],wb[elbow]),
            'wrist_world_step_deg':angle(wa[wrist],wb[wrist]),
            'wrist_relative_forearm_step_deg':angle(Rotation.from_rotvec(rv[a,wrist]),Rotation.from_rotvec(rv[b,wrist]))})
    for frame,source_frame in ((98,196),(99,198)):
        stored=Rotation.from_quat(saved_human[frame,wrist],scalar_first=True)
        if angle(stored,world(source_frame)[wrist])>1e-9:raise ValueError('Original orientation chain differs from trace')
    model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model)
    bid=model.body('right_wrist_yaw_link').id
    points=[];rotations=[]
    for frame in (98,99):
        data.qpos[:]=q[frame];mujoco.mj_forward(model,data)
        points.append(data.xpos[bid].copy());rotations.append(data.xmat[bid].reshape(3,3).copy())
    for body_name in ('right_wrist_roll_link','right_wrist_pitch_link','right_wrist_yaw_link'):
        b=model.body(body_name).id
        model.geom_rgba[model.geom_bodyid==b]=[1,.38,.04,1]
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.lookat[:]=np.mean(points,axis=0)
    camera.distance=.75;camera.azimuth=135;camera.elevation=-10
    images=[]
    with mujoco.Renderer(model,width=640,height=480) as renderer:
        for frame in (98,99):
            data.qpos[:]=q[frame];mujoco.mj_forward(model,data);renderer.update_scene(data,camera=camera)
            scene=renderer.scene
            for k,color in enumerate(([1,.15,.1,1],[.1,1,.2,1],[.15,.5,1,1])):
                geom=scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom,type=mujoco.mjtGeom.mjGEOM_ARROW,size=np.zeros(3),
                    pos=np.zeros(3),mat=np.eye(3).flatten(),rgba=color)
                mujoco.mjv_connector(geom,type=mujoco.mjtGeom.mjGEOM_ARROW,width=.005,
                    from_=data.xpos[bid],to=data.xpos[bid]+data.xmat[bid].reshape(3,3)[:,k]*.12)
                scene.ngeom+=1
            images.append(renderer.render().copy())
    args.output.mkdir(parents=True,exist_ok=False)
    plt.rcParams['font.family']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
    for ax,image,frame in zip(axes,images,(98,99)):
        ax.imshow(image);ax.axis('off')
        ax.set_title(f'输出帧 {frame} · 原帧 {source_indices[frame]}\n右腕 yaw = {np.degrees(q[frame,35]):.2f}°',fontsize=13)
    fig.suptitle('检查这一处：橙色右腕在相邻两帧之间快速转动',fontsize=17)
    fig.supxlabel('时间差约 0.01667 秒，右腕 yaw 变化 83.46°。彩色箭头表示腕部朝向；两幅使用同一相机。',fontsize=11)
    fig.savefig(args.output/'before_after.png',dpi=140);plt.close(fig)
    local_steps=[x['wrist_relative_forearm_step_deg'] for x in transitions[:2]]
    forearm_steps=[x['forearm_frame_world_step_deg'] for x in transitions[:2]]
    fig,ax=plt.subplots(figsize=(8.5,4.4),layout='constrained');x=np.arange(2)
    bars=ax.bar(x,local_steps,width=.5,color='#cc6b27')
    ax.bar_label(bars,fmt='%.2f°',padding=4)
    ax.set_xticks(x,['原帧 196 → 197','原帧 197 → 198'])
    ax.set_ylim(0,65);ax.set_ylabel('手腕相对前臂的朝向变化（度）')
    ax.set_title('人体输入中的腕部变化：每个间隔约 0.00833 秒')
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(args.output/'human_local_wrist.png',dpi=140);plt.close(fig)
    result={'status':'localized_change_not_root_cause_proven','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'question':'Is the fast wrist orientation change solely carried by the whole-body turn?',
        'hypothesis':'If the human wrist rotates substantially relative to its parent forearm, whole-body rotation alone cannot explain the input change',
        'source_motion':'cmu:90_08','source_sha256':sha(source),'trace_sha256':sha(folder/'trace.npz'),
        'report_sha256':sha(folder/'report.json'),'script_sha256':sha(__file__),
        'experiment_input_hashes':report['input_hashes'],'gmr_commit':report['gmr_commit'],'time':report['time'],
        'human_transitions':transitions,'robot_output_pair':[98,99],'source_pair':[196,198],
        'robot_wrist_yaw_deg':np.degrees(q[[98,99],35]).tolist(),
        'robot_world_wrist_step_deg':angle(Rotation.from_matrix(rotations[0]),Rotation.from_matrix(rotations[1])),
        'conventions':{'input':'SMPL-X root/body float32 rotvec; saved parent chain; right_wrist parent is right_elbow',
            'rotation_measure':'Shortest SO(3) relative angle, not subtraction of rotvec or Euler components',
            'local_vs_world':'Human wrist local rotation is relative to its parent; robot scalar yaw and total world rotation are different quantities',
            'camera':'Same world-space camera for both frames; wrist geometries highlighted orange only for display'},
        'conclusion':'Large human wrist rotation exists relative to the forearm as well as in world space. Whole-body rotation alone is insufficient. Physical correctness of the fit, arm-chain mapping and IK response remain unresolved.',
        'quality_status':'pending_review','new_ik':False,'motion_modified':False,
        'limitations':['Does not prove original observation or fitted motion is physically correct',
            'No original optical footage/marker-confidence evidence checked',
            'No contact, collision, controller or hardware validation'],
        'files_sha256':{p.name:sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(args.output),'human_transitions':transitions,'robot_wrist_yaw_deg':result['robot_wrist_yaw_deg']},indent=2))


if __name__=='__main__':main()
