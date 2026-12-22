"""Export complete, hash-checked K1 references in two views; FK playback only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from contextlib import ExitStack

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / 'third_party/GMR/assets/booster_k1/K1_serial.xml'
MODEL_HASH = 'ca24d9c2d11ec0c30827eaa7cd2183f60ff83c6aeca94659f7c482588b329303'
MOTIONS = [
    ('90_19', 'projects/01_run_up_backflip/outputs/booster_k1/cmu_90_19/'
     'run_20261218_k1_preserve_merge_v16/reference/cmu90_19_K1_50fps.npz',
     '5e265b710315c7a2e3b5bb6c307e2dcf062569795b83e09cae2ebc3d35e20d3b', 'FROZEN_v16'),
    ('85_14', 'projects/06_multiple_backflips/outputs/booster_k1/cmu_85_14/'
     'run_20261218_k1_85_balanced_final_v3/reference/cmu85_14_K1_50fps.npz',
     'c34bc3137edabc84333ad6d23ebd6ea8402ad0da127b0ece52cfdbb1ff6f16b9', 'BALANCED_v3'),
]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def render(item, dest, human_panel=False):
    clip, relative, expected, version = item
    source = ROOT / relative
    assert sha(source) == expected and sha(XML) == MODEL_HASH
    with np.load(source, allow_pickle=False) as archive:
        q = np.c_[archive['root_pos_w'], archive['root_quat_w'], archive['joint_pos']].astype(float)
        names = archive['joint_names'].tolist()
        fps = float(archive['fps'][0])
    human=None;trace_path=source.parent.parent/'trace.npz'
    if human_panel:
        with np.load(trace_path,allow_pickle=False) as trace:
            assert np.array_equal(trace['qpos_wxyz'].astype(np.float32),q.astype(np.float32))
            assert np.allclose(trace['timestamps_s'],np.arange(len(q))/fps)
            assert trace['human_joint_names'][:22].tolist()==['pelvis','left_hip','right_hip','spine1','left_knee','right_knee','spine2','left_ankle','right_ankle','spine3','left_foot','right_foot','neck','left_collar','right_collar','head','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
            human=trace['human_positions_m'][:,:22].copy()
        assert len(human)==len(q) and np.isfinite(human).all()
    model = mujoco.MjModel.from_xml_path(str(XML))
    assert names == [model.joint(i).name for i in range(1, model.njnt)]
    assert q.shape[1] == model.nq and np.isfinite(q).all() and fps == 50
    # Display original visual meshes and the world floor, hide duplicate collision
    # shapes in memory only. No model file or motion value is changed.
    physical_robot = (model.geom_bodyid != 0) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
    model.geom_rgba[physical_robot, 3] = 0
    width, height = 640, 720
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    data = mujoco.MjData(model)
    low, high = 0., 0.
    for pose in q:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        low = min(low, float(data.xpos[1:, 2].min()) - .15)
        high = max(high, float(data.xpos[1:, 2].max()) + .2)
    cameras = []
    for azimuth in (135, 45):
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.azimuth, camera.elevation = azimuth, -15
        camera.distance = max(3.2, (high - low) * 1.9)
        camera.lookat[2] = (low + high) / 2
        cameras.append(camera)
    video = dest / f'cmu{clip}_K1_{version}_FULL_50fps.mp4'
    with ExitStack() as stack:
        renderer=stack.enter_context(mujoco.Renderer(model,height=height,width=width))
        writer=stack.enter_context(imageio.get_writer(video,fps=fps,codec='libx264',quality=8,macro_block_size=2,ffmpeg_log_level='error',pixelformat='yuv420p'))
        if human is not None:
            hm=mujoco.MjModel.from_xml_string('<mujoco><visual><global offwidth="640" offheight="720"/></visual><asset><texture name="t" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".1 .15 .2" width="128" height="128"/><material name="floor" texture="t" texrepeat="1 1" texuniform="true"/></asset><worldbody><light pos="0 0 5"/><geom type="plane" size="0 0 1" material="floor"/></worldbody></mujoco>')
            hd=mujoco.MjData(hm);mujoco.mj_forward(hm,hd)
            hr=stack.enter_context(mujoco.Renderer(hm,height=height,width=width))
            hc=mujoco.MjvCamera();mujoco.mjv_defaultCamera(hc);hc.azimuth=135;hc.elevation=-15
            hc.distance=max(4.8,float(human[:,:,2].max()-min(0.,human[:,:,2].min()))*1.9);hc.lookat[2]=.9
            parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
        for i, pose in enumerate(q):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            views = []
            for number, camera in enumerate(cameras):
                if human is not None and number==0:
                    hc.lookat[:2]=human[i,0,:2];hr.update_scene(hd,camera=hc)
                    for child,parent in enumerate(parents):
                        if parent<0:continue
                        g=hr.scene.geoms[hr.scene.ngeom]
                        mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.array([.018,.018,.018]),np.zeros(3),np.eye(3).ravel(),np.array([.15,.55,.95,1.]))
                        mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.018,human[i,parent],human[i,child]);hr.scene.ngeom+=1
                    frame=hr.render().copy()
                    cv2.putText(frame,'HUMAN FK INPUT / native metres',(15,height-20),cv2.FONT_HERSHEY_SIMPLEX,.5,(245,245,245),1,cv2.LINE_AA)
                    views.append(frame);continue
                if human is not None:camera=cameras[0]
                camera.lookat[:2] = pose[:2]
                renderer.update_scene(data, camera=camera)
                frame = renderer.render().copy()
                cv2.putText(frame, f'VIEW {number+1}', (15, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (245, 245, 245), 1, cv2.LINE_AA)
                views.append(frame)
            image = np.hstack(views)
            cv2.rectangle(image, (0, 0), (1280, 80), (22, 25, 30), -1)
            lines = [f'CMU {clip} | K1 {version} | FULL {len(q)} FRAMES | {i+1}/{len(q)} | {i/fps:.2f}s',
                     'LEFT: HUMAN FK INPUT | RIGHT: K1 | INDEPENDENT CAMERA ZOOM; SAME TIMESTAMPS' if human_panel else 'ACTUAL NPZ / FK PLAYBACK | 50 FPS | TWO VIEWS | CAMERA FOLLOWS XY',
                     'NO PHYSICS SIMULATION | CONTACT FEASIBILITY NOT CERTIFIED']
            for row, label in enumerate(lines):
                cv2.putText(image, label, (15, 22 + 23*row), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, (242, 242, 242), 1, cv2.LINE_AA)
            writer.append_data(image)
            if i in (0, len(q)//2, len(q)-1):
                imageio.imwrite(dest / f'cmu{clip}_frame_{i:05d}.png', image)
            if (i+1) % 250 == 0:
                print(f'{clip}: {i+1}/{len(q)} frames', flush=True)
    with imageio.get_reader(video) as reader:
        encoded = reader.count_frames()
        metadata = reader.get_meta_data()
    assert encoded == len(q) and metadata['fps'] == fps
    assert sha(source) == expected and sha(XML) == MODEL_HASH
    result = dict(motion_id='cmu:'+clip, reference=relative, source_sha256=expected,
                  video=video.name, video_sha256=sha(video), frames=encoded, fps=fps,
                  timestamp_span_s=(len(q)-1)/fps, encoded_duration_s=len(q)/fps,
                  size=[1280, 720], robot_model_sha256=MODEL_HASH,
                  renderer_sha256=sha(Path(__file__)), physics_stepped=False,
                  qpos_modified=False, interpolation=False,
                  camera='Two fixed azimuths 135/45 degrees; following root XY only',
                  display='Original visual meshes; duplicate collision geometry hidden in memory',
                  limitations='Kinematic reference playback; not contact, dynamics or hardware validation')
    if human_panel:
        result.update(human_trace=trace_path.relative_to(ROOT).as_posix(),human_trace_sha256=sha(trace_path),human_display='Actual saved first22 SMPL-X FK joint positions and anatomical skeleton; native metres, no human surface, independent camera zoom; not IK target scaling',camera='Both azimuth135, following own root XY; independent fixed zoom')
    (dest / f'cmu{clip}_render_report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'COMPLETE {video.name}: {encoded} frames', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--index', type=Path, help='Optional hash-bound reference manifest')
    parser.add_argument('--clip', choices=['85_14', '90_19'])
    parser.add_argument('--label', default='REVIEW', help='ASCII version label for the video')
    parser.add_argument('--human-input-panel',action='store_true')
    args = parser.parse_args()
    dest = args.output.resolve()
    assert dest.is_relative_to(ROOT) and not dest.exists(), 'Use a fresh workspace directory'
    dest.mkdir(parents=True)
    shutil.copyfile(__file__, dest / Path(__file__).name)
    motions = MOTIONS
    if args.index:
        assert args.label.isascii() and args.label.replace('_', '').isalnum()
        motions = [(entry['motion_id'].split(':')[1], entry['reference'], entry['sha256'], args.label)
                   for entry in json.loads(args.index.read_text('utf-8'))['references']]
    if args.clip:
        motions = [entry for entry in motions if entry[0] == args.clip]
    assert motions
    results = [render(item, dest,args.human_input_panel) for item in motions]
    (dest / 'manifest.json').write_text(json.dumps(dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(), motions=results), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
