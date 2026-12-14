"""Export a complete audited G1 candidate; optionally attach scoped trial-data admission."""
import argparse,copy,hashlib,json,pickle,shutil,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from retarget_projects_g1 import portable_export


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',type=Path);p.add_argument('--metadata',type=Path,help='Explicit export descriptor; native numerical report is retained separately');p.add_argument('--admission',type=Path,help='Explicit reviewed decision tied to exact training file and whole-clip evidence; never starts training');p.add_argument('--training-folder',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    exp=args.experiment.resolve();out=args.output.resolve();training_folder=(args.training_folder or exp/'supermimic_reference').resolve();training_folder.relative_to(exp)
    er=json.loads((args.metadata or exp/'report.json').read_text(encoding='utf-8'))
    parent=ROOT/er['parent_run'];old=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    expected=Path(old['source_path']).parent.parent/'outputs/unitree_g1'/old['source']['motion_id'].replace(':','_')
    if out.parent!=expected or not out.name.startswith('run_'):raise ValueError('Use a new version directory under this motion output tree')
    if out.exists():raise FileExistsError(out)
    audit=json.loads((exp/'audit/report.json').read_text(encoding='utf-8'))
    contact=json.loads((exp/'contact_audit/report.json').read_text(encoding='utf-8')) if (exp/'contact_audit/report.json').exists() else None
    between=json.loads((exp/'interpolation.json').read_text(encoding='utf-8'))
    clock=Path(er['clock_report']) if er.get('clock_report') else ROOT/'evaluation/reports/cmu90_19_clock_verified_v1.json' if old['source']['motion_id']=='cmu:90_19' else None
    if clock:clock=clock.resolve()
    cr=json.loads(clock.read_text(encoding='utf-8')) if clock else None
    digest=sha(exp/'motion.npz')
    assert digest==er['output_sha256']==audit['motion_sha256']==between['motion_sha256']
    if contact:assert digest==contact['motion_sha256']
    assert sha(parent/'trace.npz')==er['parent_trace_sha256'] and sha(parent/'report.json')==er['parent_report_sha256']
    assert all(sha(ROOT/k)==v for k,v in er['input_hashes'].items())
    assert sha(Path(old['source_path']))==old['source']['sha256']
    if cr:assert old['source']['sha256']==cr['npz_sha256']
    assert sha(exp/'producer.py')==er['code_sha256'] and sha(exp/'optimizer.py')==er['optimizer_sha256']
    with np.load(exp/'motion.npz',allow_pickle=False) as z:q=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s']
    trace_path=Path(er['human_trace']) if er.get('human_trace') else parent/'trace.npz'
    if er.get('human_trace'):assert sha(trace_path)==er['human_trace_sha256']
    with np.load(trace_path,allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    with np.load(exp/'audit/fk.npz',allow_pickle=False) as z:
        fk=z['robot_positions_m'];t['robot_body_names']=z['robot_body_names'];t['robot_parents']=z['robot_parents']
    assert q.shape==(len(times),36) and np.array_equal(indices,t['source_frame_indices']) and np.array_equal(times,t['timestamps_s'])
    assert np.isfinite(q).all() and audit['joint_limit_violation_rad']<1e-5
    checks={'finite_full_clip_and_original_sampling':True,'native_120fps_verified':cr is not None and cr['status']=='native_clock_verified_120fps',
        'sampled_ground_no_penetration_over_1mm':audit['all_mesh_min_height_m']>=-.001,
        'configured_floor_no_penetration_over_1mm':audit['configured_floor_below_minus1mm_frames']==0,
        'sampled_physical_and_hand_proxy_no_penetration_over_1mm':audit['minimum_physical_and_hand_proxy_distance_m']>=-.001,
        'specified_subframe_ground_no_penetration_over_1mm':not between['floor_below_minus1mm_samples'],
        'specified_subframe_proxy_no_penetration_over_1mm':not between['self_below_minus1mm_samples'],
        'experimental_velocity_9rad_s_budget':audit['max_joint_velocity_rad_s']<=9.001,
        'experimental_acceleration_150rad_s2_budget':audit['max_joint_acceleration_rad_s2']<=150.01,
        'coupled_ankle_limits':audit['coupled_tendon_violation_max']<=1e-6,
        'physical_collider_floor':audit['physical_collision_min_height_m']>=-1e-5,
        'subframe_no_negative_distance_beyond_10microns':between['self_proxy_min_signed_distance_m']>=-1e-5 and between['all_mesh_min_height_m']>=-1e-5,
        'contact_force_and_moment_feasibility_validated':False,'controlled_dynamic_tracking_validated':False,'semantic_label_reviewed':False}
    admission=None;trial_review=None;ready=False
    if args.admission:
        admission=json.loads(args.admission.read_text(encoding='utf-8'))
        review_path=Path(admission.get('review_path',exp/'trial_review/report.json'));trial_review=json.loads(review_path.read_text(encoding='utf-8'))
        assert admission['decision'] in ['data_ready_for_controlled_training_trial','not_ready_for_training_trial']
        assert admission['experiment_motion_sha256']==digest==trial_review['motion_sha256']
        assert admission['review_sha256']==sha(review_path)
        assert admission['training_reference_sha256']==trial_review['training_reference_sha256']
        reference=(ROOT/trial_review['training_reference_path']).resolve();reference.relative_to(training_folder)
        assert sha(reference)==admission['training_reference_sha256'] and admission['rationale'].strip()
        assert admission['controlled_tracking_validated'] is False and admission['policy_training_completed'] is False and admission['real_robot_validated'] is False
        for key,value in trial_review['evidence_sha256'].items():
            path=(ROOT/key).resolve();path.relative_to(ROOT);assert sha(path)==value,key
        for key,value in admission.get('additional_evidence_sha256',{}).items():
            path=(ROOT/key).resolve();path.relative_to(ROOT);assert sha(path)==value,key
        ready=admission['decision']=='data_ready_for_controlled_training_trial'
        if ready:assert trial_review['format_and_kinematic_checks_passed'] and all(trial_review['checks'].values())
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,out/'snapshot_exporter.py')
    if admission:
        shutil.copyfile(args.admission,out/'admission.json');shutil.copyfile(review_path,out/'trial_review.json');shutil.copyfile(review_path.parent/'producer.py',out/'trial_review_producer.py')
        if admission.get('additional_evidence_sha256'):
            evidence_dir=out/'additional_evidence';evidence_dir.mkdir();entries={}
            for key,value in admission['additional_evidence_sha256'].items():
                source=(ROOT/key).resolve();name=source.parent.name+'__'+source.name;assert not (evidence_dir/name).exists();shutil.copyfile(source,evidence_dir/name);entries[key]={'file':name,'sha256':value}
            write(evidence_dir/'index.json',entries)
    if args.metadata:shutil.copyfile(args.metadata,out/'export_metadata.json')
    xml=ROOT/er.get('robot_model','third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml');tree=ET.parse(xml).getroot();meshdir=xml.parent/tree.find('compiler').get('meshdir','.')
    assets=[xml]+[meshdir/node.get('file') for node in tree.findall('./asset/mesh')]
    write(out/'model_assets.json',{str(path.relative_to(ROOT)):sha(path) for path in assets})
    for name in ['producer.py','optimizer.py','mesh_separation.py','subframe_geometry.py','contact_targets.py','trajectory_coordinates.py','plane_geometry.py','centroidal_force.py','hand_load_path.py','trajectory_rates.py','support_target_correction.py','finalizer.py','force_fit_wrapper.py','force_fit_residual.py','force_fit_derivatives.py','waist_load_wrapper.py','required_joint_effort.py']:
        if (exp/name).exists():shutil.copyfile(exp/name,out/('snapshot_'+name))
    t['qpos_wxyz']=q;t['robot_positions_m']=fk;np.savez_compressed(out/'trace.npz',**t)
    shutil.copyfile(parent/'mapping.json',out/'mapping.json')
    shutil.copyfile(parent/'category.json',out/'category.json')
    shutil.copyfile(exp/'audit/frames.csv',out/'frames.csv');shutil.copyfile(exp/'audit/tracking.csv',out/'mapping_errors.csv')
    if contact:shutil.copyfile(exp/'contact_audit/contacts.csv',out/'contact_errors.csv')
    for source,name in [(exp/'report.json','optimization.json'),(exp/'audit/report.json','kinematic_audit.json'),(exp/'interpolation.json','interpolation_audit.json')]:shutil.copyfile(source,out/name)
    if contact:shutil.copyfile(exp/'contact_audit/report.json',out/'contact_audit.json')
    if training_folder.exists():shutil.copytree(training_folder,out/'supermimic_reference')
    if admission:
        folder=out/'supermimic_reference';shutil.copyfile(training_folder/'conversion.json',folder/'source_conversion.json')
        conversion=json.loads((folder/'conversion.json').read_text(encoding='utf-8'));conversion.update(training_eligible=ready,data_ready_for_training_trial=ready,quality_admission_scope='controlled_trial_reference_only',quality_authority='../admission.json',source_conversion_report_sha256=sha(folder/'source_conversion.json'),status='format_verified_and_trial_data_admitted' if ready else 'format_verified_data_not_admitted');write(folder/'conversion.json',conversion)
    quality_sources=[(training_folder/'audit/report.json' if args.training_folder else exp/'training_file_audit/report.json','training_file_audit.json'),(training_folder/'interpolation.json' if args.training_folder else exp/'training_file_interpolation.json','training_file_interpolation_audit.json'),(training_folder/'dynamics_screen/report.json' if args.training_folder else exp/'training_file_dynamics_screen/report.json','training_file_dynamics_screen.json'),(exp/'dynamics_margin30/report.json','dynamics_margin30.json')]
    for source,name in quality_sources:
        if source.exists():shutil.copyfile(source,out/name)
    if (exp/'dynamics_screen/report.json').exists():shutil.copyfile(exp/'dynamics_screen/report.json',out/'dynamics_screen.json')
    if (exp/'hand_capacity/report.json').exists():shutil.copyfile(exp/'hand_capacity/report.json',out/'hand_capacity.json')
    if (exp/'termination_record.json').exists():shutil.copyfile(exp/'termination_record.json',out/'termination_record.json')
    if (exp/'force_fit_arguments.json').exists():shutil.copyfile(exp/'force_fit_arguments.json',out/'force_fit_arguments.json')
    if (exp/'support_scale_comparison.json').exists():shutil.copyfile(exp/'support_scale_comparison.json',out/'support_scale_comparison.json')
    if er.get('target_corrections'):shutil.copyfile(Path(er['target_corrections']['path']),out/'target_corrections.json')
    if er.get('contact_targets'):shutil.copyfile(Path(er['contact_targets']['path']),out/'contact_targets.json')
    with (out/'robot_motion.pkl').open('wb') as f:pickle.dump({'fps':er['time']['target_fps'],'root_pos':q[:,:3],'root_rot':q[:,[4,5,6,3]],'dof_pos':q[:,7:],'local_body_pos':None,'link_body_list':None},f)
    profile={'parent_run':str(parent.relative_to(ROOT)),'experiment':str(exp.relative_to(ROOT)),
        'experiment_motion_sha256':digest,'experiment_report_sha256':sha(exp/'report.json'),'clock_report':str(clock.relative_to(ROOT)) if clock else None,
        'model_asset_manifest_sha256':sha(out/'model_assets.json'),
        'clock_report_sha256':sha(clock) if clock else None,'method':er.get('method','Sparse multi-frame Gauss-Newton/OSQP using original mapped stage2 goals and explicit recorded geometry/contact constraints'),
        'settings':er['settings'],'termination':er.get('termination'),'window_output_frames':er.get('window_output_frames'),'target_corrections':er.get('target_corrections'),'root_policy':er['root_policy'],'self_collision_policy':er['self_collision_policy'],'contact_targets':er.get('contact_targets'),
        'subframe_geometry':er.get('subframe_geometry'),'centroidal_force':er.get('centroidal_force'),'hand_load_path':er.get('hand_load_path'),'force_fit_extension':er.get('force_fit_extension'),'robot_model':str(xml.relative_to(ROOT)),'human_trace':er.get('human_trace'),'no_training_approval':not ready,'no_training_executed':True,'data_ready_for_training_trial':ready,'training_eligibility_scope':'controlled_trial_reference_only' if ready else None}
    write(out/'profile.json',profile)
    if er.get('waist_load_extension'):
        profile['waist_load_extension']=er['waist_load_extension']
        write(out/'profile.json',profile)
    report=copy.deepcopy(old);report.update(status='complete_temporal_research_candidate',quality_status='pending_review',profile=profile,
        metrics=audit,training_eligible=False,admission_checks=checks,
        pending_checks=['Review inferred hand/foot contact phases and residuals','Review nominal inverse-dynamics residuals and controller requirements','Validate controlled dynamic tracking in the training environment'],
        limitations=['Original input and all previous candidates preserved','Research rate budgets are not actuator specifications','Static material-point targets are inferred, not measured contact forces','Specified subframe sampling is not a continuous-time or triangle-mesh collision proof','No reinforcement learning or dynamic tracking executed'])
    report.update(data_ready_for_training_trial=ready,controlled_tracking_validated=False,policy_training_completed=False,real_robot_validated=False)
    if admission:
        report.update(status='complete_reviewed_reference',quality_status=admission['decision'],training_eligible=ready,training_eligibility_scope='controlled_trial_reference_only',quality_authority='admission.json',admission_checks=trial_review['checks'],historical_strict_diagnostic_checks=checks,pending_checks=admission['follow_up'],remaining_risks=admission['remaining_risks'])
    report['time']=dict(er['time'])
    if cr:report['time'].update(timing_status=cr['status'],timing_policy='Native C3D matched to source NPZ; see explicit human trace and recorded target time grid')
    report['parent_input_hashes']={**old.get('parent_input_hashes',{}),**old['input_hashes']}
    report['ik_config_path']=str((out/'mapping.json').relative_to(ROOT)).replace('\\','/')
    report['parent_baseline_config']=copy.deepcopy(old['config'])
    report['config']={
        'experiment_id':out.name,'algorithm':'independent_training_adaptation_extension',
        'method':profile['method'],'no_custom_extensions':False,
        'upstream_revision':old.get('gmr_commit'),'parent_baseline':str(parent.relative_to(ROOT)),
        'target_fps':er['time']['target_fps'],'robot_model':str(xml.relative_to(ROOT)),
        'question':'Can explicit trajectory and recorded model constraints improve this complete motion?',
        'ik_config':report['ik_config_path'],
        'solver':'osqp_convex_root_xyz' if er.get('method','').startswith('Convex root-XYZ') else 'osqp_multiframe_gauss_newton',
        'settings':er['settings'],'source_grid_policy':'Full native-time motion resampled by the recorded human FK trace; see time and optimization.json',
        'timing_conflict_policy':'native_clock_verified' if cr else 'unverified_declared_clock',
        'notes':'Parent settings are historical baseline provenance only. Actual extension settings and sampling are recorded in profile, time and optimization.json.'}
    provenance=[xml,out/'model_assets.json',out/'mapping.json',out/'profile.json',out/'snapshot_exporter.py']+([clock] if clock else [])
    if er.get('target_corrections'):provenance.append(out/'target_corrections.json')
    if admission:provenance.extend([out/'admission.json',out/'trial_review.json'])
    report['input_hashes']={str(path.relative_to(ROOT)):sha(path) for path in provenance}
    write(out/'report.json',report);portable_export(out,report)
    category=json.loads((out/'category.json').read_text(encoding='utf-8'));category.update(batch_id=out.name,quality_status=report['quality_status'],training_eligible=ready,data_ready_for_training_trial=ready,training_eligibility_scope=report.get('training_eligibility_scope'),parent_output_dir=str(parent.relative_to(ROOT)),revision_provenance=str((out/'report.json').relative_to(ROOT)));write(out/'category.json',category)
    with np.load(out/'robot_motion.npz',allow_pickle=False) as z:
        assert np.array_equal(z['qpos_wxyz'],q) and np.array_equal(z['root_quat_xyzw'],q[:,[4,5,6,3]])
    with (out/'robot_motion.pkl').open('rb') as f:legacy=pickle.load(f)
    assert np.array_equal(legacy['dof_pos'],q[:,7:]) and np.array_equal(legacy['root_rot'],q[:,[4,5,6,3]])
    write(out/'integrity.json',{str(path.relative_to(out)).replace('\\','/'):sha(path) for path in out.rglob('*') if path.is_file()})
    print(json.dumps({'output':str(out),'frames':len(q),'admission_checks':report['admission_checks'],'training_eligible':ready,'training_eligibility_scope':report.get('training_eligibility_scope')},indent=2))


if __name__=='__main__':main()
