"""Lesson 01: real SMPL-X walking preview and a frame-controlled human/G1 view.

Reuses experiment 0001's G1 trajectory. No IK solve or physics step is executed.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import imageio.v2 as imageio
import mujoco
import numpy as np
import smplx
from smplx.joint_names import JOINT_NAMES
import torch

PROJECT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=PROJECT/'experiments/0001_g1_walk_baseline/run_001')
    p.add_argument('--output',type=Path,default=PROJECT/'visualization/demos/walk-lesson')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();torch.set_num_threads(2)
    baseline=json.loads((a.baseline/'report.json').read_text(encoding='utf-8'))
    if baseline['source']['motion_id']!='cmu:08_01' or baseline['time']['target_fps']!=30:
        raise ValueError('This first lesson is specifically the CMU 08_01, 30 fps baseline')
    models=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    source=Path(baseline['source_path'])
    if sha(source)!=baseline['source']['sha256']:raise ValueError('Motion source changed')
    with np.load(a.baseline/'trace.npz',allow_pickle=False) as z:
        trace={k:z[k].copy() for k in z.files}
    with np.load(source,allow_pickle=False) as z:
        fields={k:z[k].copy() for k in ('betas','root_orient','pose_body','pose_hand','pose_jaw','pose_eye','trans')}
        gender=str(z['gender'].item());fps=float(z['mocap_frame_rate'])
        array_info={k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in ('poses','betas','root_orient','pose_body','pose_hand','pose_jaw','pose_eye','trans')}
    spec=models['smplx'];weight=PROJECT/spec['model_root']/'smplx'/f"SMPLX_{gender.upper()}.{spec['extension']}"
    body=smplx.create(str(PROJECT/spec['model_root']),model_type='smplx',gender=gender,
        ext=spec['extension'],num_betas=spec['num_betas'],use_pca=False,batch_size=1)
    body.eval();faces=body.faces
    model=mujoco.MjModel.from_xml_path(str(PROJECT/models['robots']['unitree_g1']['mjcf']))
    robot=mujoco.MjData(model);mujoco.mj_forward(model,robot)
    neutral=robot.xpos.copy();root_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'pelvis')
    names=list(JOINT_NAMES[:22]);parents=body.parents[:22].cpu().numpy()
    mapping={'pelvis':'pelvis','left_knee':'left_knee_link','right_knee':'right_knee_link',
             'left_foot':'left_toe_link','right_foot':'right_toe_link'}
    indices=trace['source_frame_indices'];times=trace['timestamps_s']
    local_rotation=np.concatenate([fields['root_orient'][:,None,:],fields['pose_body'].reshape(-1,21,3)],axis=1)[indices]
    human_positions=[];max_body_difference=0.
    fig=plt.figure(figsize=(4.8,4.8),dpi=100)
    ax=fig.add_subplot(111,projection='3d');ax.set(xlim=(-.75,.75),ylim=(-.75,.75),zlim=(-.1,1.95))
    ax.set_box_aspect((1.5,1.5,2.05));ax.view_init(elev=10,azim=135);ax.set_axis_off()
    grid=np.linspace(-.65,.65,5)
    for x in grid:
        ax.plot([x,x],[-.65,.65],[0,0],color='.85',lw=.5)
        ax.plot([-.65,.65],[x,x],[0,0],color='.85',lw=.5)
    surface=Poly3DCollection([],linewidths=0,edgecolors='none');ax.add_collection3d(surface)
    title=fig.suptitle('',fontsize=11)
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.lookat[:]=[0,0,.8];camera.distance=2.5;camera.azimuth=135;camera.elevation=-15
    light=np.array([.35,-.5,.8]);light/=np.linalg.norm(light)
    base_color=np.array([.18,.48,.70])
    with mujoco.Renderer(model,height=480,width=480) as renderer, \
         imageio.get_writer(a.output/'human-walk.mp4',fps=30,macro_block_size=2) as human_writer, \
         imageio.get_writer(a.output/'human-g1-reference.mp4',fps=30,macro_block_size=2) as pair_writer:
        renderer.update_scene(robot,camera=camera)
        imageio.imwrite(a.output/'g1-neutral.png',renderer.render())
        for i,idx in enumerate(indices):
            tensor=lambda x:torch.as_tensor(x,dtype=torch.float32)
            with torch.no_grad():
                out=body(betas=tensor(fields['betas']).reshape(1,-1),
                    global_orient=tensor(fields['root_orient'][idx:idx+1]),
                    body_pose=tensor(fields['pose_body'][idx:idx+1]),transl=tensor(fields['trans'][idx:idx+1]),
                    left_hand_pose=tensor(fields['pose_hand'][idx:idx+1,:45]),
                    right_hand_pose=tensor(fields['pose_hand'][idx:idx+1,45:]),
                    jaw_pose=tensor(fields['pose_jaw'][idx:idx+1]),
                    leye_pose=tensor(fields['pose_eye'][idx:idx+1,:3]),reye_pose=tensor(fields['pose_eye'][idx:idx+1,3:]),
                    return_verts=True)
            vertices=out.vertices[0].cpu().numpy();joints=out.joints[0,:22].cpu().numpy()
            if not np.isfinite(vertices).all() or not np.isfinite(joints).all():raise ValueError('Non-finite human mesh/FK')
            human_positions.append(joints)
            max_body_difference=max(max_body_difference,float(abs(joints-trace['human_positions_m'][i,:22]).max()))
            displayed=vertices.copy();displayed[:,:2]-=joints[0,:2]
            triangles=displayed[faces]
            normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            shade=.38+.62*np.clip(normals@light,0,1)
            surface.set_verts(triangles);surface.set_facecolor(shade[:,None]*base_color)
            title.set_text(f'SMPL-X human | source frame {idx} | {times[i]:.3f} s')
            fig.canvas.draw();human=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()
            human_writer.append_data(human)
            robot.qpos[:]=trace['qpos_wxyz'][i];robot.qpos[:2]=0
            mujoco.mj_forward(model,robot);renderer.update_scene(robot,camera=camera)
            rendered=renderer.render().copy()
            pair_writer.append_data(np.concatenate([human,rendered],axis=1))
            if i in (0,len(indices)//2):
                suffix='first-frame' if i==0 else 'mid-frame'
                imageio.imwrite(a.output/f'{suffix}-human.png',human)
                imageio.imwrite(a.output/f'{suffix}-human-g1.png',np.concatenate([human,rendered],axis=1))
            if (i+1)%10==0:print(f'Mesh lesson rendered {i+1}/{len(indices)} frames',flush=True)
    plt.close(fig)
    if max_body_difference>1e-5:raise ValueError('Full source hand/face changed body FK relative to baseline')
    human_positions=np.stack(human_positions)
    data={'indices':indices.tolist(),'times':times.tolist(),'original_frames':int(array_info['trans']['shape'][0]),
          'display_fps':30,'human':np.round(human_positions,6).tolist(),'human_names':names,
          'human_parents':parents.tolist(),'robot':np.round(trace['robot_positions_m'],6).tolist(),
          'robot_names':trace['robot_body_names'].tolist(),'robot_parents':trace['robot_parents'].tolist(),
          'robot_root':root_id,'neutral':np.round(neutral,6).tolist(),'mapping':mapping,
          'local_rotation':np.round(local_rotation,6).tolist()}
    template=PROJECT/'visualization/templates/walk-lesson.html'
    html=template.read_text(encoding='utf-8').replace('__WALK_DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')))
    target=a.output/'walk-fk-lesson.html';target.write_text(html,encoding='utf-8')
    if target.stat().st_size>1024**2:raise ValueError('Inline demo exceeds 1 MB')
    keypoints=[]
    for human_name,robot_name in mapping.items():
        hj=names.index(human_name);rj=list(trace['robot_body_names']).index(robot_name)
        keypoints.append({'human_joint':human_name,'g1_body':robot_name,
            'human_frame0_world_m':human_positions[0,hj].tolist(),
            'g1_reference_world_m':neutral[rj].tolist(),
            'g1_baseline_frame0_world_m':trace['robot_positions_m'][0,rj].tolist(),
            'human_input_rotation_vector_rad':local_rotation[0,hj].tolist()})
    with (a.output/'frame0-keypoints.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(keypoints[0]));w.writeheader();w.writerows(keypoints)
    report={'status':'lesson_generated','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'question':'How do stored pose parameters become visible human geometry and named world joint positions?',
        'hypothesis':'Source pose parameters and the SMPL-X structure determine the visible body and world joint positions; G1 requires an independent model/IK stage',
        'source_path':str(source),'source_sha256':sha(source),'model_sha256':sha(weight),
        'code_sha256':sha(__file__),'template_sha256':sha(template),'source_array_info':array_info,
        'upstream_gmr_revision':baseline['gmr_commit'],
        'environment':{pkg:importlib.metadata.version(pkg) for pkg in ('torch','smplx','numpy','mujoco','matplotlib')},
        'baseline_report_sha256':sha(a.baseline/'report.json'),'baseline_trace_sha256':sha(a.baseline/'trace.npz'),
        'robot_xml_sha256':sha(PROJECT/models['robots']['unitree_g1']['mjcf']),
        'sampling':{'source_fps':fps,'display_fps':30,'original_frames':277,'display_frames':len(indices),
                    'source_indices':indices.tolist(),'timestamp_span_s':float(times[-1]-times[0])},
        'human_policy':'Source body, hand, jaw and eye parameters are passed to SMPL-X; expression defaults to zero; flat_hand_mean retains model default',
        'max_body_fk_difference_to_baseline_m':max_body_difference,'first_frame_keypoints':keypoints,
        'display_conventions':{'units':'meters and radians','axis':'Z up',
            'centering':'Visualization only: each pelvis XY is centered separately; Z is unchanged',
            'interactive_projection':'Same orthographic scale for both skeletons',
            'mesh_video':'Separate renderer cameras; pixel heights must not be used as proportional measurements'},
        'new_ik_solved':False,'physics_stepped':False,'g1_animation':'Existing experiment 0001 original-weight trajectory',
        'limitations':['30 fps is integer-stride preview without an anti-alias filter',
            'Human foot joint and robot toe body are different landmarks; displayed coordinates are not matching-error metrics',
            'Reference model pose is not a dynamically balanced standing controller',
            'Baseline G1 motion is not accepted quality or hardware-ready'],
        'elapsed_s':round(time.monotonic()-started,2)}
    (a.output/'lesson-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':report['status'],'output':str(a.output),'body_fk_difference_m':max_body_difference,
                      'inline_bytes':target.stat().st_size,'elapsed_s':report['elapsed_s']},indent=2),flush=True)


if __name__=='__main__':main()
