"""Render only the two explicitly requested revision candidates, without overwrite."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
import numpy as np
import torch
from motion_pipeline.revision_renderer import render,sha,save


def main():
    cases=[('88_05','run_20261212_group01_native60_candidate','native60',
            '88_05：核实 60 FPS、全 149 帧、初始化/腕部权重/连续性组合候选'),
           ('90_19','run_20261212_group01_posture1','posture1',
            '90_19：连续性 cost=1 候选，520 帧')]
    work=PROJECT/'visualization/demos/group01-revisions-v1'
    if work.exists():raise FileExistsError('Choose a new review version; preserve this page and videos')
    work.mkdir(parents=True,exist_ok=False)
    # Snapshot the old videos and source payloads before producing anything new.
    old_videos={str(p.relative_to(PROJECT)):sha(p) for p in (PROJECT/'projects').rglob('*.mp4')}
    save(work/'old_videos_before.json',old_videos)
    hashes={}
    for mid,run,_,_ in cases:
        folder=PROJECT/f'projects/01_run_up_backflip/outputs/unitree_g1/cmu_{mid}/{run}'
        integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
        for name,h in integrity.items():
            if sha(folder/name)!=h:raise ValueError('Candidate payload integrity mismatch')
        hashes[str(folder.relative_to(PROJECT))]=integrity
    models=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    torch.set_num_threads(2);cache={};items=[]
    renderer=PROJECT/'motion_pipeline/revision_renderer.py';rh=sha(renderer)
    snapshot=work/'input_snapshot';snapshot.mkdir()
    shutil.copyfile(renderer,snapshot/renderer.name);shutil.copyfile(__file__,snapshot/Path(__file__).name)
    for mid,run,short,label in cases:
        folder=PROJECT/f'projects/01_run_up_backflip/outputs/unitree_g1/cmu_{mid}/{run}'
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            q=z['qpos_wxyz'];indices=z['source_frame_indices']
        k,j=np.unravel_index(np.abs(np.diff(q[:,7:],axis=0)).argmax(),(len(q)-1,29))
        screen={'peak_output_pair':[int(k),int(k+1)],'peak_source_pair':indices[k:k+2].tolist(),
            'review_triggers':['pending_quality_review'],'timing_status':report['time']['timing_status'],
            'file_label':mid+'_'+short,'short_label':short,'revision_label':label}
        destination=folder/'visualization_revision_v1'
        if destination.exists():raise FileExistsError('Revision video directory already exists')
        print(f'Rendering revised {mid}: {len(q)} frames',flush=True)
        meta=render(folder,destination,screen,models,cache,rh)
        items.append({'motion_id':mid,'label':label,'run':run,'folder':str(destination.relative_to(PROJECT)).replace('\\','/'),
            'video':str((destination/meta['video_name']).relative_to(PROJECT)).replace('\\','/'),
            'frames':meta['frames'],'fps':meta['fps'],'report_sha256':sha(destination/'review.json')})
    for name,h in old_videos.items():
        if sha(PROJECT/name)!=h:raise ValueError('An old video changed')
    for folder,integrity in hashes.items():
        for name,h in integrity.items():
            if sha(PROJECT/folder/name)!=h:raise ValueError('A motion payload changed')
    save(work/'manifest.json',{'status':'complete','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'items':items,'old_videos_verified_unchanged':len(old_videos),'candidate_payloads_unchanged':True,
        'renderer_sha256':rh,'runner_sha256':sha(__file__),'quality_status':'pending_review',
        'note':'Revision videos only; original gallery and original videos are preserved. No new IK or physics.'})
    print(json.dumps(items,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
