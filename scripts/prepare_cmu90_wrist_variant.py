"""Materialize a complete, traceable wrist-refit input and recompute human FK.

Raw ZIP entries containing object metadata are copied as bytes, never unpickled.
The original simulator markers are retained under source_markers_sim; the new
markers_sim field is explicitly labelled as a surface-frame reconstruction.
"""
import argparse,hashlib,io,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from motion_pipeline.smplx_adapter import load_human_frames


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def npy(value):
    stream=io.BytesIO();np.lib.format.write_array(stream,np.asarray(value),allow_pickle=False);return stream.getvalue()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output=a.output.resolve()
    assert a.output.resolve().is_relative_to(ROOT/'projects/01_run_up_backflip/derived/cmu_90_19')
    a.output.mkdir(parents=True,exist_ok=False)
    audit=ROOT/'evaluation/diagnostics/cmu90_19_surface_wrist_refit_v3';r=json.loads((audit/'report.json').read_text(encoding='utf-8'));trial='observations_temporal100'
    for name,digest in r['input_hashes'].items():assert sha(ROOT/name)==digest,name
    assert sha(audit/(trial+'.npz'))==r['output_hashes'][trial+'.npz']
    b=r['baseline'];v=r['trials'][trial]
    assert v['right_arm_marker_mean_m']<b['right_arm_marker_mean_m'] and v['right_arm_marker_p95_m']<b['right_arm_marker_p95_m'] and v['wrist60_max_step_deg']<b['wrist60_max_step_deg']
    source=ROOT/'projects/01_run_up_backflip/motions/90_19_stageii.npz'
    parent=ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261213_paper_training_damp50_v1'
    with np.load(source,allow_pickle=False) as z:old=z['poses'];names=z['labels'].tolist();latent=z['latent_labels'].tolist()
    with np.load(audit/(trial+'.npz'),allow_pickle=False) as z:poses=z['poses'];ids=z['source_indices'];window_pred=z['predicted_markers_m'];assert z['marker_names'].tolist()==names
    with np.load(audit/'baseline.npz',allow_pickle=False) as z:pred=z['predicted_markers_m'].copy()
    pred[ids]=window_pred;new_sim=pred[:,[names.index(n) for n in latent]]
    columns=[57,58,59,63,64,65];fixed=[j for j in range(165) if j not in columns]
    assert np.array_equal(poses[:,fixed],old[:,fixed]) and np.array_equal(poses[:761],old[:761]) and np.array_equal(poses[804:],old[804:])
    metadata={'status':'derived_input_candidate_not_official_download_or_human_truth','original_source_sha256':sha(source),'audit':str((audit/'report.json').relative_to(ROOT)),
        'selected_trial':trial,'changed_source_frames':[761,803],'changed_joints':['right_elbow','right_wrist'],
        'markers_sim':'Reconstructed surface-frame markers using current official SMPL-X model; not an original MoSh rerun',
        'source_markers_sim':'Byte-preserved original markers_sim array, in latent_labels order','training_eligible':False}
    destination=a.output/'90_19_stageii.npz'
    with zipfile.ZipFile(source) as original,zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as output:
        for info in original.infolist():
            content=original.read(info.filename)
            if info.filename=='poses.npy':content=npy(poses)
            elif info.filename=='pose_body.npy':content=npy(poses[:,3:66])
            elif info.filename=='markers_sim.npy':output.writestr('source_markers_sim.npy',content);content=npy(new_sim)
            output.writestr(info.filename,content)
        output.writestr('input_variant_metadata.npy',npy(json.dumps(metadata)))
    with zipfile.ZipFile(source) as original,zipfile.ZipFile(destination) as new:
        for info in original.infolist():
            if info.filename not in ['poses.npy','pose_body.npy','markers_sim.npy']:assert original.read(info.filename)==new.read(info.filename)
    with np.load(destination,allow_pickle=False) as z:assert np.array_equal(z['pose_body'],z['poses'][:,3:66])
    with np.load(parent/'trace.npz',allow_pickle=False) as z:
        base={k:z[k].copy() for k in ['timestamps_s','source_frame_indices','human_positions_m','human_quaternions_wxyz','human_joint_names','human_parents']}
    torch.set_num_threads(4);spec=json.loads((ROOT/'configs/models.local.json').read_text(encoding='utf-8'))['smplx'];_,hp,hq,hn,parents,adapter=load_human_frames(destination,spec,ROOT,base['source_frame_indices'])
    assert hn==base['human_joint_names'].tolist() and np.array_equal(parents,base['human_parents'])
    outside=(base['source_frame_indices']<=760)|(base['source_frame_indices']>=804)
    outside_error=float(np.abs(hp[outside]-base['human_positions_m'][outside]).max());assert outside_error<2e-6
    descendants={19}
    for j,parent_id in enumerate(parents):
        if parent_id in descendants:descendants.add(j)
    unaffected=[j for j in range(len(hn)) if j not in descendants]
    unchanged_error=float(np.abs(hp[:,unaffected]-base['human_positions_m'][:,unaffected]).max());assert unchanged_error<2e-6
    base['human_positions_m']=hp;base['human_quaternions_wxyz']=hq;trace=a.output/'human_trace.npz';np.savez_compressed(trace,**base)
    files=[source,destination,audit/'report.json',audit/(trial+'.npz'),audit/'baseline.npz',ROOT/'assets/body_models/smplx/SMPLX_MALE.pkl',ROOT/'motion_pipeline/smplx_adapter.py',Path(__file__).resolve()]
    manifest={'status':'input_research_candidate_for_controlled_retarget_comparison','motion_id':'cmu:90_19','original_source_sha256':sha(source),
        'corrected_source':str(destination.relative_to(ROOT)),'human_trace':str(trace.relative_to(ROOT)),'human_trace_sha256':sha(trace),
        'input_hashes':{str(x.relative_to(ROOT)):sha(x) for x in files},'human_adapter':adapter,'changes':metadata,
        'verification':{'outside_window_fk_max_coordinate_difference_m':outside_error,'other_body_fk_max_coordinate_difference_m':unchanged_error,
            'elbow60_max_step_before_after_deg':[b['elbow60_max_step_deg'],v['elbow60_max_step_deg']],
            'wrist60_max_step_before_after_deg':[b['wrist60_max_step_deg'],v['wrist60_max_step_deg']],
            'marker_mean_before_after_m':[b['right_arm_marker_mean_m'],v['right_arm_marker_mean_m']]},
        'time':{'source_fps':120,'source_frames':1040,'retarget_fps':60,'retarget_frames':520,'source_indices':[0,1038]},
        'conventions':{'position':'m, source Z-up','human_quaternion':'wxyz','pose':'local axis-angle radians'},'training_eligible':False,
        'limitations':['In-sample input fit; marker observations not independently certified.','Elbow global peak increased; must compare robot result rather than approve solely on wrist peak.','No contact, collision, dynamics or training acceptance.']}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest['verification'],indent=2))


if __name__=='__main__':main()
