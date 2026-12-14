"""Render full final training-adaptation clips, using their actual human/model provenance.

Derived from revision_renderer.py; old renderers and videos remain untouched.
All saved qpos frames are assigned directly; FK only, no physics or new IK.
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
from scipy.spatial.transform import Rotation,Slerp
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
    human_trace=PROJECT/report['profile']['human_trace']
    human_meta_path=human_trace.parent/'report.json'
    human_meta=json.loads(human_meta_path.read_text(encoding='utf-8'))
    if sha(human_trace)!=human_meta['output_sha256']:raise ValueError('Human sampling trace changed')
    source=PROJECT/human_meta['actual_human_source']
    if sha(source)!=human_meta['source_sha256']:raise ValueError('Actual human input changed')
    if sha(Path(report['source_path']))!=report['source']['sha256']:raise ValueError('Original human source changed')
    integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
    for name in ('trace.npz','report.json'):
        if sha(folder/name)!=integrity[name]:raise ValueError('Export integrity mismatch')
    xml=PROJECT/report['profile']['robot_model']
    if sha(xml)!=hashes[str(xml.relative_to(PROJECT))]:raise ValueError('G1 model changed')
    with np.load(source,allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in ('betas','root_orient','pose_body','trans')}
        gender=str(z['gender'].item())
    spec_body=models['smplx']
    weight=PROJECT/spec_body['model_root']/'smplx'/f'SMPLX_{gender.upper()}.{spec_body["extension"]}'
    if sha(weight)!=human_meta['body_model_sha256']:raise ValueError('Body model changed')
    if gender not in cache:
        body=smplx.create(str(PROJECT/spec_body['model_root']),model_type='smplx',gender=gender,
            ext=spec_body['extension'],num_betas=spec_body['num_betas'],use_pca=False,batch_size=1)
        body.eval();cache[gender]=body
    body=cache[gender];faces=body.faces
    with np.load(folder/'trace.npz',allow_pickle=False) as z:
        q=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s']
        human_saved=z['human_positions_m'];robot_saved=z['robot_positions_m'];body_names=z['robot_body_names'].tolist()
    # Exactly the local-rotation sampling policy used by prepare_training_grid_trace.
    grid=np.arange(len(arrays['trans']),dtype=float)
    if indices.min()<0 or indices.max()>grid[-1]:raise ValueError('Outside native human interval')
    for field in ['root_orient','pose_body']:
        values=arrays[field].reshape(len(grid),-1,3)
        arrays[field]=np.stack([Slerp(grid,Rotation.from_rotvec(values[:,j]))(indices).as_rotvec()
                               for j in range(values.shape[1])],axis=1).reshape(len(indices),-1)
    arrays['trans']=np.stack([np.interp(indices,grid,arrays['trans'][:,j]) for j in range(3)],axis=1)
    def human_batch(begin):
        ids=np.arange(begin,min(begin+16,len(indices)));n=len(ids)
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
    width,height=1280,720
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
    video_name=screen['file_label']+'_FINAL_TRAIN_ADAPT_50fps.mp4'
    dest.mkdir(parents=True,exist_ok=False)
    snapshots={0:'first.png',len(q)//2:'middle.png',peak:'peak_joint_change.png',len(q)-1:'last.png'}
    for t in screen.get('key_times_s',[]):snapshots[int(round(t*fps))]=f'key_{t:.2f}s.png'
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
                labels=[f'{report["source"]["motion_id"]} | FINAL ADAPT {screen["short_label"]} | {i}/{len(q)-1} @ {fps} FPS | source {indices[i]} | {times[i]:.3f}s',
                    'BLUE: SMPL-X surface (IK input) | WHITE: G1 | camera follows XY; world trajectory preserved',
                    screen['status_label']+' | QPOS/FK PLAYBACK - NOT A PHYSICS OR POLICY TEST']
                for line,text in enumerate(labels):
                    cv2.putText(image,text,(12,22+line*24),cv2.FONT_HERSHEY_SIMPLEX,.46,(240,242,245),1,cv2.LINE_AA)
                for key_time,note in screen.get('time_notes',[]):
                    if abs(times[i]-key_time)<=.22:
                        cv2.putText(image,note,(12,height-18),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,180,85),2,cv2.LINE_AA)
                writer.append_data(image);written+=1
                if i in snapshots:imageio.imwrite(dest/snapshots[i],image)
            if begin and begin%320==0:print(f'  render {begin}/{len(q)}',flush=True)
    reader=imageio.get_reader(dest/video_name)
    actual_frames=reader.count_frames();video_meta=reader.get_meta_data();reader.close()
    if actual_frames!=len(q) or written!=len(q) or abs(video_meta['fps']-fps)>1e-9:
        raise ValueError('Encoded video omits frames or changes FPS')
    meta={'status':'complete_all_export_frames','motion_id':report['source']['motion_id'],
        'created_at_utc':datetime.now(timezone.utc).isoformat(),'renderer_sha256':renderer_hash,'revision_label':screen['revision_label'],'video_name':video_name,
        'original_source_sha256':report['source']['sha256'],'actual_human_source':str(source.relative_to(PROJECT)),
        'actual_human_source_sha256':sha(source),'human_sampling_report_sha256':sha(human_meta_path),'trace_sha256':sha(folder/'trace.npz'),'report_sha256':sha(folder/'report.json'),
        'robot_xml_sha256':sha(xml),'smplx_weight_sha256':sha(weight),
        'experiment_input_hashes':hashes,'gmr_commit':report['gmr_commit'],
        'environment':{p:importlib.metadata.version(p) for p in ('numpy','mujoco','smplx','torch','imageio','opencv-python')},
        'frames':written,'fps':fps,'size':[width,height],'first_source_frame':float(indices[0]),'last_source_frame':float(indices[-1]),
        'timestamp_span_s':float(times[-1]-times[0]),'video_duration_s':written/fps,
        'full_source_coverage':f'Every saved frame; source clock {report["time"]["source_fps"]} Hz, stride {report["time"]["stride"]}; no new decimation',
        'human_policy':'Actual SMPL-X surface with source root/body/betas; zero hand, face and expression inputs matching the retargeting adapter',
        'camera':'Follows pair midpoint in XY, fixed Z and distance; does not change G1 state',
        'human_display_offset_m':offset.tolist(),'robot_root_transform':'None',
        'max_human_joint_difference_m':max_human_error,'max_robot_fk_difference_m':max_robot_error,
        'initial_mesh_reconstruction_error_m':reconstruction,'peak_output_pair':screen['peak_output_pair'],
        'peak_source_pair':screen['peak_source_pair'],'review_triggers':screen['review_triggers'],
        'timing_status':screen['timing_status'],'quality_status':report['quality_status'],
        'data_ready_for_training_trial':report['data_ready_for_training_trial'],'rendered_motion':'final trace qpos_wxyz, no modification',
        'method':'Independent training adaptation, not the unmodified paper baseline',
        'new_ik':False,'physics_stepped':False,
        'limitations':['Rendering does not change the source admission decision; no policy or hardware validation',
            'Following camera aids inspection; use stored root trajectories or old fixed-camera preview to judge world travel',
            'FPS-conflicted clips retain provisional declared timing',
            'Human hand/face parameters are the adapter input, not the full original hand/face capture'],
        'elapsed_s':round(time.monotonic()-started,2)}
    meta['files_sha256']={p.name:sha(p) for p in dest.iterdir() if p.is_file()}
    save(dest/'review.json',meta)
    return meta



def main():
    import html
    import os
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index',type=Path,default=PROJECT/'data/indexes/retargeting/run_20261213_training_adapt_trial_v1/manifest.json')
    parser.add_argument('--version',default='run_20261214_final_training_adapt_v1')
    parser.add_argument('--gallery',type=Path,default=PROJECT/'visualization/demos/final-training-adapt-20261214-v1')
    args=parser.parse_args()
    if not re.fullmatch(r'run_[A-Za-z0-9_]+',args.version):raise ValueError('Unsafe version')
    args.gallery=args.gallery.resolve();args.gallery.relative_to(PROJECT)
    if args.gallery.exists():raise FileExistsError('Preserve previous gallery; choose new gallery and version')
    rows=json.loads(args.index.read_text(encoding='utf-8'))['clips']
    if {r['motion_id'] for r in rows}!={'cmu:90_19','cmu:85_14'}:raise ValueError('Only the two authorized final clips')
    args.gallery.mkdir(parents=True,exist_ok=False)
    old_videos={str(p.relative_to(PROJECT)):sha(p) for p in (PROJECT/'projects').rglob('*.mp4')}
    save(args.gallery/'old_videos_before.json',old_videos)
    torch.set_num_threads(2)
    models=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    cache={};items=[];payloads={};rh=sha(__file__)
    shutil.copyfile(__file__,args.gallery/'renderer.py')
    for row in rows:
        folder=PROJECT/row['output_dir']
        integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
        for name,digest in integrity.items():
            if sha(folder/name)!=digest:raise ValueError(f'Payload changed: {name}')
        payloads[row['output_dir']]=integrity
        for name,digest in json.loads((folder/'model_assets.json').read_text(encoding='utf-8')).items():
            if sha(PROJECT/name)!=digest:raise ValueError(f'Model changed: {name}')
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            q=z['qpos_wxyz'];indices=z['source_frame_indices']
        k=int(np.unravel_index(np.abs(np.diff(q[:,7:],axis=0)).argmax(),(len(q)-1,29))[0])
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        mid=row['motion_id'].split(':')[1]
        ready=report['data_ready_for_training_trial']
        screen={'peak_output_pair':[k,k+1],'peak_source_pair':indices[k:k+2].tolist(),
            'review_triggers':report.get('remaining_risks',[]),'timing_status':report['time']['timing_status'],
            'file_label':'cmu'+mid,'short_label':folder.name,'revision_label':'Final independent training-adaptation output',
            'status_label':'90_19: CONDITIONAL TRIAL REFERENCE' if ready else '85_14: RESEARCH CANDIDATE - WAIST LOAD NOT CLEARED',
            'key_times_s':[5.24,5.5,6.14] if ready else [10.42,11.18],
            'time_notes':[(5.24,'REVIEW: small convex-proxy overlap'),(5.5,'REVIEW: contact-force transition'),(6.14,'REVIEW: contact-force transition')]
                         if ready else [(10.42,'OFFLINE DIAGNOSTIC: waist demand 138 Nm vs model limit 50 Nm'),(11.18,'OFFLINE DIAGNOSTIC: waist demand 132 Nm vs model limit 50 Nm')]}
        dest=folder.parent/'visualizations'/args.version
        if dest.exists():raise FileExistsError(dest)
        print(f'Rendering {mid}: all {len(q)} frames at 50 Hz',flush=True)
        meta=render(folder,dest,screen,models,cache,rh)
        item={'motion_id':row['motion_id'],'source_output':row['output_dir'],
              'video':str((dest/meta['video_name']).relative_to(PROJECT)).replace('\\','/'),
              'review':str((dest/'review.json').relative_to(PROJECT)).replace('\\','/'),
              'frames':meta['frames'],'fps':meta['fps'],'video_duration_s':meta['video_duration_s'],
              'data_ready_for_training_trial':ready,'video_sha256':sha(dest/meta['video_name']),
              'review_sha256':sha(dest/'review.json')}
        items.append(item)
        save(args.gallery/'progress.json',{'completed':items})
        print(f'Completed {mid}: {meta["elapsed_s"]}s; human FK error {meta["max_human_joint_difference_m"]:.3g}m',flush=True)
    for name,digest in old_videos.items():
        if sha(PROJECT/name)!=digest:raise ValueError('Old video changed')
    for folder,integrity in payloads.items():
        for name,digest in integrity.items():
            if sha(PROJECT/folder/name)!=digest:raise ValueError('Motion payload changed')
    save(args.gallery/'manifest.json',{'status':'complete','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'source_index_sha256':sha(args.index),'items':items,'renderer_sha256':rh,
        'old_videos_verified_unchanged':len(old_videos),'motion_payloads_unchanged':True,
        'new_ik':False,'physics_stepped':False,'training_started':False})
    cards=[]
    for item in items:
        video=PROJECT/item['video']
        url=Path(os.path.relpath(video,args.gallery)).as_posix()
        poster=Path(os.path.relpath(video.parent/'first.png',args.gallery)).as_posix()
        status='有条件准入首轮受控试训参考' if item['data_ready_for_training_trial'] else '研究候选：腰部负荷尚未通过'
        cards.append(f'<section><h2>{html.escape(item["motion_id"])} · {status}</h2><p>完整 {item["frames"]} 帧 · 50 FPS · {item["video_duration_s"]:.2f} 秒 · 原速播放</p><video controls preload="metadata" poster="{html.escape(poster,quote=True)}" src="{html.escape(url,quote=True)}"></video><p><a href="{html.escape(url,quote=True)}">打开完整 MP4</a></p></section>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>最终 G1 动作可视化 · 2026-12-14</title><style>body{margin:24px auto;max-width:1280px;padding:0 20px;background:#141820;color:#edf2f7;font:16px system-ui}section{margin:28px 0}video{width:100%;background:#000}a{color:#8fc8ff}p{line-height:1.7}</style><h1>最终训练适配版本 · 完整动作</h1><p>蓝色：实际 SMPL-X 人体输入；白色：G1。50 Hz 逐帧姿态回放，未重新求解 IK，未进行动力学或策略测试。人体仅平移显示以便比较；机器人原始世界轨迹保留，镜头跟随。</p>'+''.join(cards)+'</html>'
    (args.gallery/'index.html').write_text(page,encoding='utf-8')
    print('Both complete videos verified. Gallery: '+str(args.gallery/'index.html'),flush=True)


if __name__=='__main__':main()
