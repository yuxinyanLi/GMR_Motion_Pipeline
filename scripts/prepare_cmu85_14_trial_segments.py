"""Prepare independent continuous 85_14 segments for explicit engineering review.

Does not approve the full motion or automatically approve the selected files.
Each segment is loaded and diagnosed again after recomputing its endpoint rates.
"""
import argparse,hashlib,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
from scipy.ndimage import binary_dilation

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def rel(p):return str(Path(p).resolve().relative_to(ROOT)).replace('\\','/')

def run(folder,script,*args):
    command=[sys.executable,str(ROOT/'scripts'/script),*[str(x) for x in args]]
    r=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    write(folder/(script.removesuffix('.py')+'_execution.json'),{'command':command,'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError((script,r.stderr[-1500:]))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',type=Path)
    p.add_argument('--training-folder',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--component-trigger',type=float,default=.9);p.add_argument('--guard-frames',type=int,default=5);p.add_argument('--min-frames',type=int,default=51)
    args=p.parse_args();exp=args.experiment.resolve();training=args.training_folder.resolve();out=args.output.resolve()
    exp_report=read(exp/'report.json');parent=ROOT/exp_report['parent_run'];parent_report=read(parent/'report.json')
    assert parent_report['source']['motion_id']=='cmu:85_14'
    expected=ROOT/'projects/06_multiple_backflips/outputs/unitree_g1/cmu_85_14'
    if out.parent!=expected or not out.name.startswith('run_'):raise ValueError('Use a new owning 85_14 version directory')
    out.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,out/'producer.py')
    motion=training/'reference_qpos_50fps.npz';screen=training/'dynamics_screen';waist=training/'waist_audit'
    sr=read(screen/'report.json');wr=read(waist/'report.json')
    assert sr['motion_sha256']==wr['motion_sha256']==sha(motion)
    with np.load(motion,allow_pickle=False) as z:full={k:z[k].copy() for k in z.files}
    with np.load(ROOT/exp_report['human_trace'],allow_pickle=False) as z:human={k:z[k].copy() for k in z.files}
    q=full['qpos_wxyz'];n=len(q);assert len(human['human_positions_m'])==n
    residual=np.load(screen/'residuals.npz')['normalized_generalized_residual']
    effort=np.load(waist/'effort.npz');fraction=(abs(effort['required_nm'])/effort['nominal_limits_nm']).max(axis=1)
    assert residual.shape==(n,35) and np.isfinite(residual).all()
    bad=(abs(residual).max(axis=1)>args.component_trigger)|(effort['foot_only_candidate_support']&(fraction>1.00001))
    if args.guard_frames:bad=binary_dilation(bad,iterations=args.guard_frames)
    ids=np.flatnonzero(~bad);groups=[g for g in np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(g)>=args.min_frames]
    write(out/'selection.json',{'status':'candidate_segment_selection_not_full_clip_admission','source_motion_sha256':sha(motion),
        'component_trigger':args.component_trigger,'waist_fraction_trigger':1.00001,'guard_frames':args.guard_frames,'minimum_frames':args.min_frames,
        'trigger_note':'Scoped conservative curation rule for this trial, not a universal trainability law',
        'ranges':[[int(g[0]),int(g[-1])] for g in groups],'excluded_frames':np.flatnonzero(bad).tolist()})
    xml=ROOT/exp_report['robot_model'];items=[]
    for number,g in enumerate(groups,1):
        folder=out/f'segment_{number:02d}';folder.mkdir();clip_id=f'cmu85_14_s{number:02d}'
        local_time=np.arange(len(g))/50;native=full['source_frame_indices'][g].copy()
        np.savez_compressed(folder/'motion.npz',qpos_wxyz=q[g],timestamps_s=local_time,source_frame_indices=native,joint_names=full['joint_names'])
        h={k:(v[g].copy() if v.ndim and len(v)==n else v.copy()) for k,v in human.items()}
        h.update(qpos_wxyz=q[g],timestamps_s=local_time,source_frame_indices=native)
        np.savez_compressed(folder/'human_trace.npz',**h)
        run(folder,'export_cmu90_19_supermimic.py',folder/'motion.npz','--clip-id',clip_id,'--output',folder/'supermimic_reference')
        tf=folder/'supermimic_reference';converted=tf/'reference_qpos_50fps.npz'
        with np.load(converted,allow_pickle=False) as z:tq=z['qpos_wxyz'].copy()
        assert np.array_equal(tq,q[g])
        aligned=folder/'reference_source_aligned.npz'
        np.savez_compressed(aligned,qpos_wxyz=tq,timestamps_s=local_time,source_frame_indices=native,joint_names=full['joint_names'])
        run(folder,'evaluate_cmu90_19_candidate.py',aligned,'--parent',parent,'--robot-model',xml,'--human-trace',folder/'human_trace.npz','--output',folder/'audit')
        run(folder,'check_cmu90_19_interpolation.py',aligned,'--robot-model',xml,'--subdivisions',4,'--output',folder/'interpolation.json')
        run(folder,'screen_cmu90_19_inverse_dynamics.py',aligned,'--output',folder/'dynamics_screen')
        run(folder,'audit_cmu85_14_waist.py',aligned,'--screen',folder/'dynamics_screen','--output',folder/'waist_audit')
        audit=read(folder/'audit/report.json');between=read(folder/'interpolation.json');dyn=read(folder/'dynamics_screen/report.json');wa=read(folder/'waist_audit/report.json');conv=read(tf/'conversion.json')
        checks={'actual_reference_loader':conv['actual_reference_loader_constructor_passed'],
            'same_poses_as_source_subset':True,'all_frames_force_diagnostic_solved':dyn['solved_frames']==len(g) and not dyn['unsolved_frames'],
            'model_ranges':audit['joint_limit_violation_rad']<1e-5,'coupled_ankles':audit['coupled_tendon_violation_max']<1e-6,
            'nominal_motor_speed_conservative20rad_s':audit['max_joint_velocity_rad_s']<=20.,
            'saved_ground_within3mm':min(audit['all_mesh_min_height_m'],audit['physical_collision_min_height_m'])>=-.003,
            'saved_self_within3mm':audit['minimum_physical_and_hand_proxy_distance_m']>=-.003,
            '200hz_ground_within3mm':between['all_mesh_min_height_m']>=-.003,'200hz_self_within3mm':between['self_proxy_min_signed_distance_m']>=-.003,
            'recomputed_component_under_selected_trigger':dyn['residual_max']<=args.component_trigger,
            'recomputed_waist_within_nominal_on_foot_only_frames':wa['foot_only_waist_effort_fraction_max'] is None or wa['foot_only_waist_effort_fraction_max']<=1.00001}
        path=tf/f'{clip_id}_G1_50fps.npz'
        item={'clip_id':clip_id,'source_motion_id':'cmu:85_14','source_output_frames':[int(g[0]),int(g[-1])],
            'source_times_s':full['timestamps_s'][g[[0,-1]]].tolist(),'native_source_frame_indices_first_last':native[[0,-1]].tolist(),
            'frames':len(g),'fps':50,'timestamp_span_s':float(local_time[-1]),'video_equivalent_duration_s':len(g)/50,
            'reference_npz':rel(path),'reference_sha256':sha(path),'checks':checks,'eligible_for_engineering_review':bool(all(checks.values())),
            'data_ready_for_training_trial':False,'full_clip_admitted':False,
            'force_component_max':dyn['residual_max'],'foot_only_waist_effort_fraction_max':wa['foot_only_waist_effort_fraction_max'],
            'waist_jerk_rms_rad_s3':wa['waist_jerk_rms_rad_s3'],'boundary_rates_recomputed_and_rechecked':True,
            'time_convention':'Local trial time starts at zero; native source index and original time retained separately; no concatenation',
            'controlled_tracking_validated':False,'policy_training_completed':False,'real_robot_validated':False,'semantic_label_reviewed':False}
        write(folder/'review.json',item);items.append(item)
        write(out/'progress.json',{'items':items});print(json.dumps({'segment':clip_id,'frames':len(g),'eligible':item['eligible_for_engineering_review'],'failed_checks':[k for k,v in checks.items() if not v]},ensure_ascii=False),flush=True)
    report={'status':'segment_reviews_complete_pending_engineering_admission','source_experiment':rel(exp),'source_motion_sha256':sha(motion),
        'full_clip_admitted':False,'items':items,'candidate_segment_count':len(items),'eligible_segment_count':sum(x['eligible_for_engineering_review'] for x in items),
        'producer_sha256':sha(out/'producer.py'),'source_screen_sha256':sha(screen/'report.json'),'source_waist_audit_sha256':sha(waist/'report.json'),
        'limitations':['Only explicitly accepted independent segments may enter a trial; full85_14 is not approved','Excluded portions remain in the complete research version','Reference loading and offline diagnostics do not prove learned-policy tracking','Short segments are an initial training compromise and do not cover the complete difficult sequence']}
    write(out/'report.json',report)
    write(out/'integrity_before_admission.json',{rel(p):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='integrity_before_admission.json'})

if __name__=='__main__':main()
