"""Revision-only mesh renderer. Keeps the original full-review renderer intact.

Same SMPL-X/MuJoCo rendering path, with inherited model provenance, explicit
revision labels and source-specific sampling coverage.
Original renderer SHA-256: f0abf6bd21504c405dd004186dccb90e23986141f18e09901153d659b128c864
"""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import time
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import smplx
import torch

PROJECT=Path(__file__).resolve().parents[1]

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)

def verify(folder,renderer_hash):
    meta=json.loads((folder/'review.json').read_text(encoding='utf-8'))
    if meta['renderer_sha256']!=renderer_hash:raise ValueError('Renderer changed; select a new version')
    for name,digest in meta['files_sha256'].items():
        if sha(folder/name)!=digest:raise ValueError(f'Visualization changed: {folder/name}')
    return meta

def render(folder,dest,screen,models,cache,renderer_hash):
    if dest.exists():
        meta=verify(dest,renderer_hash)
        if meta['trace_sha256']!=sha(folder/'trace.npz'):raise ValueError('Visualization trace changed')
        return meta
    started=time.monotonic()
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    hashes=dict(report.get('parent_input_hashes',{}),**report['input_hashes'])
    source=Path(report['source_path'])
    if sha(source)!=report['source']['sha256']:raise ValueError('Human source changed')
    integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
    for name in ('trace.npz','report.json'):
        if sha(folder/name)!=integrity[name]:raise ValueError('Export integrity mismatch')
    xml=PROJECT/models['robots']['unitree_g1']['mjcf']
    if sha(xml)!=hashes[str(xml.relative_to(PROJECT))]:raise ValueError('G1 model changed')
    with np.load(source,allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in ('betas','root_orient','pose_body','trans')}
        gender=str(z['gender'].item())
    spec_body=models['smplx']
    weight=PROJECT/spec_body['model_root']/'smplx'/f'SMPLX_{gender.upper()}.{spec_body["extension"]}'
    if gender not in cache:
        if sha(weight)!=hashes[str(weight.relative_to(PROJECT))]:raise ValueError('Body model changed')
        body=smplx.create(str(PROJECT/spec_body['model_root']),model_type='smplx',gender=gender,
            ext=spec_body['extension'],num_betas=spec_body['num_betas'],use_pca=False,batch_size=1)
        body.eval();cache[gender]=body
    body=cache[gender];faces=body.faces
    with np.load(folder/'trace.npz',allow_pickle=False) as z:
        q=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s']
        human_saved=z['human_positions_m'];robot_saved=z['robot_positions_m'];body_names=z['robot_body_names'].tolist()
    def human_batch(begin):
        ids=indices[begin:begin+16];n=len(ids)
        tensor=lambda a:torch.as_tensor(a,dtype=torch.float32)
        with torch.no_grad():
            result=body(betas=tensor(arrays['betas']).reshape(1,-1).expand(n,-1),
                global_orient=tensor(arrays['root_orient'][ids]),body_pose=tensor(arrays['pose_body'][ids]),
                transl=tensor(arrays['trans'][ids]),left_hand_pose=torch.zeros(n,45),right_hand_pose=torch.zeros(n,45),
                jaw_pose=torch.zeros(n,3),leye_pose=torch.zeros(n,3),reye_pose=torch.zeros(n,3),
                expression=torch.zeros(n,body.num_expression_coeffs),return_verts=True)
        return result.vertices.cpu().numpy(),result.joints[:,:human_saved.shape[1]].cpu().numpy()
    vertices,joints=human_batch(0)
    mj_spec=mujoco.MjSpec.from_file(str(xml))
    local_first=vertices[0]-joints[0,0]
    mj_spec.add_mesh(name='review_smplx_mesh',uservert=local_first.ravel().tolist(),
                     userface=faces.ravel().tolist(),smoothnormal=True)
    human_spec=mj_spec.worldbody.add_body(name='review_smplx_body')
    human_spec.add_geom(name='review_smplx_geom',type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname='review_smplx_mesh',rgba=[.13,.48,.8,1],contype=0,conaffinity=0)
    model=mj_spec.compile();data=mujoco.MjData(model)
    if model.nq!=36:raise ValueError('Render extension changed G1 DOF')
    actual=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or 'world' for i in range(len(body_names))]
    if actual!=body_names:raise ValueError('Render extension changed robot body order')
    hid=model.mesh('review_smplx_mesh').id;human_body=model.body('review_smplx_body').id
    human_geom=model.geom('review_smplx_geom').id
    va=int(model.mesh_vertadr[hid]);vn=int(model.mesh_vertnum[hid])
    na=int(model.mesh_normaladr[hid]);nn=int(model.mesh_normalnum[hid])
    fa=int(model.mesh_faceadr[hid]);nf=int(model.mesh_facenum[hid])
    if vn!=len(local_first) or nn!=vn or not np.array_equal(model.mesh_face[fa:fa+nf],faces) or not np.array_equal(model.mesh_facenormal[fa:fa+nf],faces):
        raise ValueError('SMPL-X topology changed during mesh compilation')
    mesh_rotation=Rotation.from_quat(model.mesh_quat[hid],scalar_first=True).as_matrix()
    mesh_center=model.mesh_pos[hid].copy()
    reconstruction=float(np.abs(model.mesh_vert[va:va+vn]@mesh_rotation.T+mesh_center-local_first).max())
    if reconstruction>1e-6:raise ValueError('Human mesh coordinate reconstruction mismatch')
    model.geom_rbound[human_geom]=2.5
    width,height=960,540
    model.vis.global_.offwidth=max(width,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(height,model.vis.global_.offheight)
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.azimuth=135;camera.elevation=-16
    offset=np.array([1.,1.,0.])*1.15
    low=min(float(human_saved[:,:22,2].min()),float(robot_saved[:,1:,2].min()),0.)-.15
    high=max(float(human_saved[:,:22,2].max()),float(robot_saved[:,1:,2].max()))+.2
    camera.distance=max(3.8,(high-low)*1.6)
    camera.lookat[2]=(low+high)/2
    peak=int(screen['peak_output_pair'][1]);fps=report['time']['target_fps']
    max_human_error=0.;max_robot_error=0.;written=0
    video_name=screen['file_label']+'_REVISED_60fps.mp4'
    dest.mkdir(parents=True,exist_ok=False)
    snapshots={0:'first.png',peak:'peak.png',len(q)-1:'last.png'}
    with mujoco.Renderer(model,height=height,width=width) as renderer, \
         imageio.get_writer(dest/video_name,fps=fps,codec='libx264',quality=7,macro_block_size=2) as writer:
        for begin in range(0,len(q),16):
            if begin:vertices,joints=human_batch(begin)
            difference=float(np.abs(joints-human_saved[begin:begin+len(joints)]).max())
            max_human_error=max(max_human_error,difference)
            if not np.isfinite(vertices).all() or difference>5e-6:raise ValueError('Human surface FK differs from IK input')
            for b in range(len(vertices)):
                i=begin+b
                local=(vertices[b]-joints[b,0]-mesh_center)@mesh_rotation
                model.mesh_vert[va:va+vn]=local
                triangles=local[faces]
                face_normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
                normals=np.zeros_like(local)
                for c in range(3):np.add.at(normals,faces[:,c],face_normals)
                normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
                model.mesh_normal[na:na+nn]=normals
                model.body_pos[human_body]=joints[b,0]+offset
                mujoco.mjr_uploadMesh(model,renderer._mjr_context,hid)
                data.qpos[:]=q[i];mujoco.mj_forward(model,data)
                max_robot_error=max(max_robot_error,float(np.abs(data.xpos[:len(body_names)]-robot_saved[i]).max()))
                if max_robot_error>1e-9:raise ValueError('Robot world trajectory changed during render')
                camera.lookat[:2]=(q[i,:2]+joints[b,0,:2]+offset[:2])/2
                renderer.update_scene(data,camera=camera)
                image=renderer.render().copy()
                cv2.rectangle(image,(0,0),(width,83),(22,25,30),-1)
                labels=[f'{report["source"]["motion_id"]} | REVISED {screen["short_label"]} | {i}/{len(q)-1} @ {fps} FPS | source {indices[i]} | {times[i]:.3f}s',
                    'BLUE: SMPL-X surface (IK input) | WHITE: G1 | camera follows XY; world trajectory preserved',
                    f'REVIEW ONLY | flags: {", ".join(screen["review_triggers"]) or "no numeric trigger"}'+(' | FPS CONFLICT' if screen['timing_status']=='unverified_fps_conflict' else '')]
                for line,text in enumerate(labels):
                    cv2.putText(image,text,(12,22+line*24),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,242,245),1,cv2.LINE_AA)
                if i in screen['peak_output_pair']:
                    cv2.putText(image,'PEAK JOINT CHANGE: inspect adjacent frames',(12,height-18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,85,65),2,cv2.LINE_AA)
                writer.append_data(image);written+=1
                if i in snapshots:imageio.imwrite(dest/snapshots[i],image)
            if begin and begin%320==0:print(f'  render {begin}/{len(q)}',flush=True)
    reader=imageio.get_reader(dest/video_name)
    actual_frames=reader.count_frames();video_meta=reader.get_meta_data();reader.close()
    if actual_frames!=len(q) or written!=len(q) or abs(video_meta['fps']-fps)>1e-9:
        raise ValueError('Encoded video omits frames or changes FPS')
    meta={'status':'complete_all_export_frames','motion_id':report['source']['motion_id'],
        'created_at_utc':datetime.now(timezone.utc).isoformat(),'renderer_sha256':renderer_hash,'revision_label':screen['revision_label'],'video_name':video_name,
        'source_sha256':report['source']['sha256'],'trace_sha256':sha(folder/'trace.npz'),'report_sha256':sha(folder/'report.json'),
        'robot_xml_sha256':sha(xml),'smplx_weight_sha256':hashes[str(weight.relative_to(PROJECT))],
        'experiment_input_hashes':hashes,'gmr_commit':report['gmr_commit'],
        'environment':{p:importlib.metadata.version(p) for p in ('numpy','mujoco','smplx','torch','imageio','opencv-python')},
        'frames':written,'fps':fps,'size':[width,height],'first_source_frame':int(indices[0]),'last_source_frame':int(indices[-1]),
        'timestamp_span_s':float(times[-1]-times[0]),'video_duration_s':written/fps,
        'full_source_coverage':f'Every saved frame; source clock {report["time"]["source_fps"]} Hz, stride {report["time"]["stride"]}; no new decimation',
        'human_policy':'Actual SMPL-X surface with source root/body/betas; zero hand, face and expression inputs matching the retargeting adapter',
        'camera':'Follows pair midpoint in XY, fixed Z and distance; does not change G1 state',
        'human_display_offset_m':offset.tolist(),'robot_root_transform':'None',
        'max_human_joint_difference_m':max_human_error,'max_robot_fk_difference_m':max_robot_error,
        'initial_mesh_reconstruction_error_m':reconstruction,'peak_output_pair':screen['peak_output_pair'],
        'peak_source_pair':screen['peak_source_pair'],'review_triggers':screen['review_triggers'],
        'timing_status':screen['timing_status'],'quality_status':'pending_review',
        'new_ik':False,'physics_stepped':False,
        'limitations':['No semantic, contact, self-collision, tracking dynamics or hardware approval',
            'Following camera aids inspection; use stored root trajectories or old fixed-camera preview to judge world travel',
            'FPS-conflicted clips retain provisional declared timing',
            'Human hand/face parameters are the adapter input, not the full original hand/face capture'],
        'elapsed_s':round(time.monotonic()-started,2)}
    meta['files_sha256']={p.name:sha(p) for p in dest.iterdir() if p.is_file()}
    save(dest/'review.json',meta)
    return meta
