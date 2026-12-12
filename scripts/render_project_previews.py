"""Render classified G1 outputs: real robot mesh + stored human FK skeleton.

Fixed camera, constant human display offset, original G1 world translation.
Only qpos assignment and mj_forward; no new IK or time integration.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'scripts'))
from run_g1_baseline import sha


def render(folder):
    report = json.loads((folder/'report.json').read_text(encoding='utf-8'))
    models = json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    xml = PROJECT/models['robots']['unitree_g1']['mjcf']
    if sha(xml) != report['input_hashes'][str(xml.relative_to(PROJECT))]:
        raise ValueError('Renderer robot model differs from experiment model')
    with np.load(folder/'trace.npz', allow_pickle=False) as z:
        q = z['qpos_wxyz']; human = z['human_positions_m'][:,:22].copy()
        robot = z['robot_positions_m']; parents = z['human_parents'][:22]
        t = z['timestamps_s']; indices = z['source_frame_indices']
        joint_names = z['robot_joint_names']
    fps = report['time']['target_fps']
    ratio = fps/30
    if ratio<1 or not float(ratio).is_integer():
        raise ValueError('Preview currently supports integer sampling to 30 FPS')
    preview = folder/'preview'
    preview.mkdir(exist_ok=False)
    azimuth = 135
    angle = np.radians(azimuth)
    offset = np.array([np.sin(angle),-np.cos(angle),0])*1.6
    human += offset
    points = np.concatenate([human.reshape(-1,3),robot[:,1:].reshape(-1,3)])
    low,high = points.min(axis=0),points.max(axis=0)
    model = mujoco.MjModel.from_xml_path(str(xml)); data = mujoco.MjData(model)
    camera = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = (low+high)/2
    camera.distance = max(3.0,float(np.linalg.norm(high-low))*1.5)
    camera.azimuth = azimuth; camera.elevation = -18
    speed = np.abs(np.diff(q[:,7:],axis=0)/np.diff(t)[:,None])
    frame,joint = np.unravel_index(speed.argmax(),speed.shape)
    peak = int(frame+1)
    selected = list(range(0,len(q),int(ratio)))
    snapshots = {0:'first.png',peak:'peak_velocity.png'}
    if peak==0: snapshots[peak]='peak_velocity.png'
    max_fk_difference = 0.0
    with mujoco.Renderer(model,height=480,width=640) as renderer, \
         imageio.get_writer(preview/'human_g1.mp4',fps=30,macro_block_size=2) as writer:
        for i in sorted(set(selected)|set(snapshots)):
            data.qpos[:] = q[i]
            mujoco.mj_forward(model,data)
            max_fk_difference = max(max_fk_difference,float(np.max(np.abs(data.xpos-robot[i]))))
            renderer.update_scene(data,camera=camera)
            for j,parent in enumerate(parents):
                if parent<0: continue
                scene = renderer.scene
                if scene.ngeom>=scene.maxgeom: raise ValueError('Preview scene capacity exceeded')
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom,type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    size=np.zeros(3),pos=np.zeros(3),mat=np.eye(3).flatten(),rgba=[.15,.6,1,1])
                mujoco.mjv_connector(geom,type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    width=.014,from_=human[i,int(parent)],to=human[i,j])
                scene.ngeom += 1
            image = renderer.render().copy()
            labels = [f'{report["source"]["motion_id"]} | source frame {indices[i]} | {t[i]:.3f} s',
                      'Blue: human FK (+constant XY offset) | mesh: G1',
                      'FIXED CAMERA | QPOS PLAYBACK | NOT PHYSICS / NOT APPROVED']
            if report['time']['timing_status']=='unverified_fps_conflict':
                labels.append('FPS CONFLICT: provisional NPZ timing')
            for n,line in enumerate(labels):
                cv2.putText(image,line,(10,22+n*20),cv2.FONT_HERSHEY_SIMPLEX,.43,(10,10,10),2,cv2.LINE_AA)
                cv2.putText(image,line,(10,22+n*20),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
            if i in selected: writer.append_data(image)
            if i in snapshots: imageio.imwrite(preview/snapshots[i],image)
    if max_fk_difference>1e-9: raise ValueError('Rendering FK does not reproduce stored robot FK')
    meta = {'source_motion':report['source']['motion_id'],'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'trace_sha256':sha(folder/'trace.npz'),'report_sha256':sha(folder/'report.json'),
        'renderer_sha256':sha(__file__),'robot_xml_sha256':sha(xml),
        'source_export_fps':fps,'preview_fps':30,'preview_frames':len(selected),
        'human_display_offset_m':offset.tolist(),'camera':'Fixed, fitted once to whole trajectory',
        'robot_root_transform':'None; world position and orientation are preserved',
        'timing_status':report['time']['timing_status'],'new_ik':False,'physics_stepped':False,
        'max_robot_fk_difference_m':max_fk_difference,
        'peak_joint_velocity':{'joint':str(joint_names[joint]),'rad_s':float(speed[frame,joint]),
            'output_frame_pair':[int(frame),peak], 'source_frame_pair':[int(indices[frame]),int(indices[peak])]},
        'limitations':['Human is the 22 body-joint FK skeleton, not the full SMPL-X surface',
            'Constant display offset separates figures; original trace positions are unchanged',
            'Joint/body origins and visual overlap cannot establish sole contact or collision',
            '30 FPS preview decimation may hide rapid changes; inspect full 60 FPS data',
            'Fixed whole-trajectory view can make long travel appear small']}
    meta['files_sha256']={p.name:sha(p) for p in preview.iterdir() if p.is_file()}
    (preview/'preview.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return preview


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--motion-id')
    args=p.parse_args()
    rows=json.loads(args.index.read_text(encoding='utf-8'))
    groups={}
    for row in rows:
        if row['status']=='exported' and (not args.motion_id or row['motion_id']==args.motion_id):
            groups.setdefault(row['source_sha256'],[]).append(row)
    for i,group in enumerate(groups.values(),1):
        print(f'Preview {i}/{len(groups)}: {group[0]["motion_id"]}',flush=True)
        existing=[PROJECT/r['output_dir']/'preview' for r in group
                  if (PROJECT/r['output_dir']/'preview/preview.json').exists()]
        origin=existing[0] if existing else render(PROJECT/group[0]['output_dir'])
        meta=json.loads((origin/'preview.json').read_text(encoding='utf-8'))
        for name,digest in meta['files_sha256'].items():
            if sha(origin/name)!=digest: raise ValueError('Existing preview integrity mismatch')
        for row in group:
            dest=PROJECT/row['output_dir']/'preview'
            if not dest.exists(): shutil.copytree(origin,dest)
            if not (dest/'preview.json').exists(): raise ValueError('Incomplete preview; preserve it and choose a fresh location')
    print(f'Finished previews for {len(groups)} unique exported motions',flush=True)


if __name__=='__main__': main()
