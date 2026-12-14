"""Render exactly the five admitted85_14 files; preserve payloads and old videos."""
import argparse,html,json,os,shutil
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
import render_final_training_adapt as renderer
from render_final_training_adapt import render,sha,save
ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rel(p):return Path(p).relative_to(ROOT).as_posix()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=ROOT/'projects/06_multiple_backflips/outputs/unitree_g1/cmu_85_14/run_20261214_waist_trial_segments_v1')
    p.add_argument('--version',default='run_20261214_trial_segments_v1')
    p.add_argument('--gallery',type=Path,default=ROOT/'visualization/demos/cmu85-14-trial-segments-20261214-v1')
    args=p.parse_args();bundle=args.bundle.resolve();gallery=args.gallery.resolve();gallery.relative_to(ROOT)
    manifest=read(bundle/'training_manifest.json');admission=read(bundle/'admission.json')
    assert sha(bundle/'admission.json')==manifest['quality_authority_sha256']
    assert manifest['source_motion_id']=='cmu:85_14' and not manifest['full_clip_admitted']
    assert len(manifest['references'])==5 and admission['data_ready_for_training_trial']
    integrity=read(bundle/'integrity.json')
    for name,digest in integrity.items():assert sha(bundle/name)==digest,name
    owning=bundle.parent
    destination=(owning/'visualizations'/args.version).resolve()
    destination.relative_to(owning/'visualizations')
    if gallery.exists() or destination.exists():raise FileExistsError('Use new gallery and video versions; previous outputs remain intact')
    if not args.version.startswith('run_') or '/' in args.version or '\\' in args.version:raise ValueError('Unsafe version')
    # Verify all five actual training files before creating render outputs.
    for item in manifest['references']:
        assert item['data_ready_for_training_trial'] and sha(ROOT/item['reference_npz'])==item['reference_sha256']
        assert sha(ROOT/item['review_path'])==item['review_sha256']
    original_videos={rel(v):sha(v) for v in (ROOT/'projects').rglob('*.mp4')}
    gallery.mkdir(parents=True,exist_ok=False);destination.mkdir(parents=True,exist_ok=False)
    save(gallery/'old_videos_before.json',original_videos)
    snapshot=gallery/'input_snapshot';snapshot.mkdir()
    shutil.copyfile(__file__,snapshot/'runner.py');shutil.copyfile(renderer.__file__,snapshot/'renderer.py')
    experiment=ROOT/read(bundle/'report.json')['source_experiment'];er=read(experiment/'report.json')
    parent=ROOT/er['parent_run'];parent_report=read(parent/'report.json');xml=ROOT/er['robot_model']
    assert sha(xml)==er['input_hashes'][str(xml.relative_to(ROOT))]
    models=read(ROOT/'configs/models.local.json');torch.set_num_threads(2);cache={};items=[];rh=sha(renderer.__file__)
    for number,reference in enumerate(manifest['references'],1):
        segment=bundle/f'segment_{number:02d}';stage=snapshot/f'segment_{number:02d}';stage.mkdir()
        with np.load(ROOT/reference['reference_npz'],allow_pickle=False) as z:
            q=np.c_[z['root_pos_w'],z['root_quat_w'],z['joint_pos']]
            assert z['fps'].item()==50 and q.shape==(reference['frames'],36)
        with np.load(segment/'reference_source_aligned.npz',allow_pickle=False) as z:
            assert np.array_equal(q,z['qpos_wxyz']);times=z['timestamps_s'];indices=z['source_frame_indices']
        with np.load(segment/'human_trace.npz',allow_pickle=False) as z:trace={k:z[k].copy() for k in z.files}
        assert np.array_equal(times,trace['timestamps_s']) and np.array_equal(indices,trace['source_frame_indices'])
        with np.load(segment/'audit/fk.npz',allow_pickle=False) as z:
            trace.update(robot_positions_m=z['robot_positions_m'],robot_body_names=z['robot_body_names'],robot_parents=z['robot_parents'])
        trace.update(qpos_wxyz=q)
        np.savez_compressed(stage/'trace.npz',**trace)
        report={'status':'explicit_render_input_adapter_for_admitted_segment','source_path':parent_report['source_path'],
            'source':{**parent_report['source'],'motion_id':reference['clip_id']},
            'input_hashes':{str(xml.relative_to(ROOT)):sha(xml)},'gmr_commit':er['gmr_commit'],
            'profile':{'robot_model':er['robot_model'],'human_trace':er['human_trace']},
            'time':{'target_fps':50,'source_fps':120,'stride':2.4,'timing_status':'native_clock_verified_120fps'},
            'quality_status':'conditionally_admitted_trial_segment','data_ready_for_training_trial':True,
            'full_motion_admitted':False,'training_reference_path':reference['reference_npz'],
            'training_reference_sha256':reference['reference_sha256'],'segment_review_sha256':reference['review_sha256'],
            'admission_sha256':sha(bundle/'admission.json'),'original_source_times_s':reference['source_times_s'],
            'sampling_note':'Exact actual training poses, cropped true human FK, source native indices retained; local time starts at zero'}
        save(stage/'report.json',report)
        save(stage/'integrity.json',{name:sha(stage/name) for name in ['report.json','trace.npz']})
        k=int(np.unravel_index(abs(np.diff(q[:,7:],axis=0)).argmax(),(len(q)-1,29))[0])
        screen={'peak_output_pair':[k,k+1],'peak_source_pair':indices[k:k+2].tolist(),
            'timing_status':'native_clock_verified_120fps','file_label':reference['clip_id'],
            'short_label':f's{number:02d} | source {reference["source_times_s"][0]:.2f}-{reference["source_times_s"][1]:.2f}s',
            'revision_label':'85_14 smoothed independent trial segment; full motion not admitted',
            'status_label':f'SEGMENT s{number:02d}: CONDITIONAL TRIAL REFERENCE',
            'review_triggers':['conditional_trial_only']+(['last_frame_force_residual_0.905'] if reference['manual_exception'] else []),
            'time_notes':[(float(times[-1]),'REVIEW: retained last-frame contact/force residual (0.905)')] if reference['manual_exception'] else []}
        dest=destination/f'segment_{number:02d}'
        print(f'Rendering {reference["clip_id"]}: all {len(q)} frames,50FPS',flush=True)
        result=render(stage,dest,screen,models,cache,rh)
        items.append({'clip_id':reference['clip_id'],'video':rel(dest/result['video_name']),
            'review':rel(dest/'review.json'),'video_sha256':sha(dest/result['video_name']),
            'review_sha256':sha(dest/'review.json'),'frames':result['frames'],'fps':result['fps'],
            'duration_s':result['video_duration_s'],'source_times_s':reference['source_times_s'],
            'training_reference_npz':reference['reference_npz'],'training_reference_sha256':reference['reference_sha256'],
            'manual_exception':reference['manual_exception'],'human_fk_error_m':result['max_human_joint_difference_m'],
            'robot_fk_error_m':result['max_robot_fk_difference_m']})
        save(gallery/'progress.json',{'completed':items})
    for name,digest in integrity.items():assert sha(bundle/name)==digest,name
    for name,digest in original_videos.items():assert sha(ROOT/name)==digest,name
    assert sum(item['frames'] for item in items)==421
    save(gallery/'manifest.json',{'status':'complete','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'items':items,'frames':421,'aggregate_sample_duration_s':8.42,'renderer_sha256':rh,'runner_sha256':sha(__file__),
        'source_training_manifest':rel(bundle/'training_manifest.json'),'source_training_manifest_sha256':sha(bundle/'training_manifest.json'),
        'source_bundle_integrity_sha256':sha(bundle/'integrity.json'),'original_videos_verified_unchanged':len(original_videos),
        'training_bundle_verified_unchanged':True,'new_ik':False,'physics_stepped':False,'training_started':False})
    cards=[]
    for item in items:
        video=ROOT/item['video'];url=Path(os.path.relpath(video,gallery)).as_posix()
        poster=Path(os.path.relpath(video.parent/'middle.png',gallery)).as_posix()
        note='；末帧保留接触/受力复查风险' if item['manual_exception'] else ''
        cards.append(f'<section><h2>{item["clip_id"]}</h2><p>完整 {item["frames"]} 帧 · 50FPS · {item["duration_s"]:.2f}秒；来源完整动作 {item["source_times_s"][0]:.2f}–{item["source_times_s"][1]:.2f}秒{note}</p><video controls preload="metadata" poster="{html.escape(poster,quote=True)}" src="{html.escape(url,quote=True)}"></video><p><a href="{html.escape(url,quote=True)}">打开完整 MP4</a></p></section>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>85_14 五段试训动作可视化</title><style>body{margin:24px auto;max-width:1280px;padding:0 20px;background:#141820;color:#edf2f7;font:16px system-ui}section{margin:32px 0}video{width:100%;background:#000}a{color:#8fc8ff}p{line-height:1.7}button{padding:10px 18px;font:inherit}</style><h1>85_14 · 五段试训参考</h1><p>逐帧显示实际训练文件，蓝色为 SMPL-X 人体，白色为 G1。五段独立保存，共 421 帧、8.42 秒，50FPS 原速；不是完整 85_14，也不是动力学或策略跟踪验证。</p><p>依次播放会切换到下一独立片段，片段间的来源时间间隔没有被拼成连续运动。</p><button onclick="playAll()">依次播放五段</button>'+''.join(cards)+'<script>const videos=Array.from(document.querySelectorAll("video"));let sequence=false;function playAll(){videos.forEach(v=>v.pause());sequence=true;videos[0].currentTime=0;videos[0].scrollIntoView({behavior:"smooth",block:"center"});videos[0].play();}videos.forEach((v,i)=>v.addEventListener("ended",()=>{if(sequence&&i+1<videos.length){videos[i+1].currentTime=0;videos[i+1].scrollIntoView({behavior:"smooth",block:"center"});videos[i+1].play();}else{sequence=false;}}));</script></html>'
    (gallery/'index.html').write_text(page,encoding='utf-8')
    print(json.dumps({'status':'complete','clips':5,'frames':421,'gallery':str(gallery/'index.html')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
