"""Export an explicitly UNACCEPTED local refit for 88_05 input review only.

Only poses.npy and pose_body.npy change; every other NPZ member is copied as
bytes. Earlier official/timing inputs and robot outputs remain untouched.
"""
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from audit_cmu88_input import sha,save,steps
from motion_pipeline.smplx_adapter import load_human_frames
import numpy as np
from scipy.spatial.transform import Rotation


def main():
    experiment=ROOT/'evaluation/diagnostics/cmu88_input_refit_v2'
    report=json.loads((experiment/'report.json').read_text(encoding='utf-8'))
    for path,digest in report['input_hashes'].items():
        assert sha(ROOT/path)==digest,path
    trial=experiment/'trial_temporal_10p0.npz'
    assert sha(trial)==report['output_hashes'][trial.name]
    source=ROOT/'projects/01_run_up_backflip/derived/cmu_88_05/timing_60fps_v1/88_05_stageii.npz'
    destination=source.parent.parent/'input_left_arm_UNACCEPTED_v1'
    destination.mkdir(exist_ok=False)
    output=destination/source.name
    with np.load(trial,allow_pickle=False) as z:
        poses=z['poses'];error=z['left_arm_residual_m'];ids=z['source_indices'];local_steps=z['wrist_local_steps_deg'];world_steps=z['wrist_world_steps_deg']
    with np.load(source,allow_pickle=False) as z:
        original=z['poses'];labels=z['labels'].tolist();fps=float(z['mocap_frame_rate'])
    assert poses.shape==(149,165) and fps==60 and np.isfinite(poses).all()
    changed=np.argwhere(poses!=original)
    assert changed[:,0].min()>=33 and changed[:,0].max()<=68
    assert set(changed[:,1]).issubset({54,55,56,60,61,62})
    old_members={};new_members={}
    import hashlib
    with zipfile.ZipFile(source) as src,zipfile.ZipFile(output,'w') as dst:
        for entry in src.infolist():
            data=src.read(entry.filename);old_members[entry.filename]=hashlib.sha256(data).hexdigest()
            if entry.filename in ('poses.npy','pose_body.npy'):
                stream=io.BytesIO();np.save(stream,poses if entry.filename=='poses.npy' else poses[:,3:66],allow_pickle=False);data=stream.getvalue()
            new_members[entry.filename]=hashlib.sha256(data).hexdigest();dst.writestr(entry,data)
    assert [k for k in old_members if old_members[k]!=new_members[k]]==['poses.npy','pose_body.npy']
    with zipfile.ZipFile(output) as z:
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in new_members.items())
    with np.load(output,allow_pickle=False) as z:
        assert np.array_equal(z['poses'][:,3:66],z['pose_body'])
    models=json.loads((ROOT/'configs/models.local.json').read_text(encoding='utf-8'))
    _,hp,hq,names,parents,_=load_human_frames(source,models['smplx'],ROOT,np.arange(149))
    _,cp,cq,_,_,_=load_human_frames(output,models['smplx'],ROOT,np.arange(149))
    changed_ancestors={18,20};unaffected=[]
    for j in range(len(parents)):
        chain=[];p=j
        while p>=0:
            chain.append(p);p=parents[p]
        if not (set(chain)&changed_ancestors):unaffected.append(j)
    assert np.array_equal(cp[:,unaffected],hp[:,unaffected])
    assert np.array_equal(cq[:,unaffected],hq[:,unaffected])
    wrist=names.index('left_wrist');r=Rotation.from_quat(cq[:,wrist],scalar_first=True)
    actual_world=np.degrees((r[:-1].inv()*r[1:]).magnitude())
    assert np.max(np.abs(actual_world-world_steps))<1e-4
    rows=[];marker_names=['LELB','LFRM','LIWR','LOWR','LFIN']
    old_local=steps(original[:,60:63])
    for frame in range(149):
        reasons=[]
        if 33<=frame<=68:reasons.append('local_refit_not_accepted')
        if frame>0 and old_local[frame-1]>=30:reasons.append('source_wrist_large_rotation_interval')
        if frame in ids:
            e=error[int(np.where(ids==frame)[0][0])]
            worst=float(e.max());worst_marker=marker_names[int(e.argmax())]
            if worst>.1:reasons.append('approx_marker_fit_error_above_10cm_review_trigger')
        else:worst='';worst_marker=''
        rows.append({'source_frame':frame,'c3d_absolute_frame':frame+122,'timestamp_s':frame/60,
            'refit_applied':33<=frame<=68,'source_wrist_step_from_previous_deg':'' if frame==0 else float(old_local[frame-1]),
            'candidate_wrist_step_from_previous_deg':'' if frame==0 else float(local_steps[frame-1]),
            'approx_left_arm_max_fit_error_m':worst,'worst_marker':worst_marker,
            'review_reasons':';'.join(reasons),'input_status':'UNACCEPTED_DIAGNOSTIC_CANDIDATE'})
    with (destination/'frame_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    shutil.copyfile(source.parent/'LICENSE.txt',destination/'LICENSE.txt')
    record={'created_at_utc':datetime.now(timezone.utc).isoformat(),'status':'UNACCEPTED_DIAGNOSTIC_INPUT_CANDIDATE',
        'question':'Can a marker-constrained continuous left-arm refit supply a more stable input without silently changing observations?',
        'source_path':str(source.relative_to(ROOT)),'source_sha256':sha(source),'output_sha256':sha(output),
        'producer_sha256':sha(__file__),'trial_path':str(trial.relative_to(ROOT)),'trial_sha256':sha(trial),
        'experiment_report_sha256':sha(experiment/'report.json'),'experiment':str((experiment/'report.json').relative_to(ROOT)),
        'selection':'Temporal cost 10 diagnostic candidate; lowers peak rotation and mean/p95 fit error, but worsens worst marker. NOT accepted or selected for robot retargeting.',
        'parameters':report['policy'],'metrics':report['trials']['10p0'],'baseline_metrics':report['baseline'],
        'validation':{'changed_npz_members':['poses.npy','pose_body.npy'],'all_other_member_bytes_unchanged':True,
            'all_149_samples_retained':True,'fps':60,'source_markers_unchanged':True,'root_shape_unchanged':True,
            'body_pose_full_pose_consistent':True,'unaffected_human_fk_byte_equal':True,
            'max_human_left_wrist_position_change_m':float(np.linalg.norm(cp[:,wrist]-hp[:,wrist],axis=1).max()),
            'candidate_world_rotation_step_max_deg':float(actual_world.max())},
        'untouched_member_sha256':{k:v for k,v in new_members.items() if old_members[k]==v},
        'limits':['Approximate latent marker attachments, not exact MoSh surface fitting',
            'Mean and p95 improvement do not validate the worst marker or real human wrist orientation',
            'Raw C3D contains processed zero residuals for this arm, no calibrated per-frame observation uncertainty',
            'No robot IK or visualization; previously selected output and input remain the baseline',
            'Copied object/cache metadata is historical source content; not recalculated or executed'],
        'default_input_remains':str(source.relative_to(ROOT))}
    save(destination/'provenance.json',record)
    save(destination/'integrity.json',{p.name:sha(p) for p in destination.iterdir() if p.is_file()})
    save(ROOT/'evaluation/reports/cmu88_input_candidate_validation_v1.json',record)
    print('Saved UNACCEPTED candidate:',output,flush=True)
    print('Changed entries only poses.npy and pose_body.npy; full source markers and 149 samples retained.',flush=True)


if __name__=='__main__':
    main()
