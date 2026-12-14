"""Summarize an entire reference and its actual training file; do not auto-approve."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def dynamics(folder,count,dt):
    report=read(folder/'report.json');array=np.load(folder/'residuals.npz')['normalized_generalized_residual']
    assert array.shape==(count,35) and np.isfinite(array).all(), 'Incomplete force diagnostic'
    assert report['solved_frames']==count and not report['unsolved_frames']
    rows=list(csv.DictReader((folder/'frames.csv').open(encoding='utf-8')));events=[]
    maximum=np.abs(array).max(axis=1)
    for threshold in [.25,.5,1.]:
        ids=np.flatnonzero(maximum>threshold)
        for group in np.split(ids,np.where(np.diff(ids)>1)[0]+1):
            if not len(group):continue
            events.append({'trigger':threshold,'first_frame':int(group[0]),'last_frame':int(group[-1]),'first_time_s':float(rows[group[0]]['time_s']),'last_time_s':float(rows[group[-1]]['time_s']),'samples':len(group),'sample_coverage_s':len(group)*dt,'maximum_component':float(maximum[group].max())})
    summary={'frames':count,'query_margin_m':report['query_margin_m'],'median_max_component':float(np.median(maximum)),'p95_max_component':float(np.percentile(maximum,95)),'maximum_component':float(maximum.max()),'root_force_norm_max_over_bw':float(np.linalg.norm(array[:,:3],axis=1).max()),'root_moment_norm_max_over_bw_halfmeter':float(np.linalg.norm(array[:,3:6],axis=1).max()),'motor_residual_fraction_effort_max':float(np.abs(array[:,6:]).max()),'diagnostic_events':events,'triggers_are_not_admission_thresholds':True}
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',type=Path);p.add_argument('--comparison',type=Path);p.add_argument('--training-folder',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args();exp=args.experiment;out=args.output
    training_folder=args.training_folder or exp/'supermimic_reference';ta_path=training_folder/'audit/report.json' if args.training_folder else exp/'training_file_audit/report.json';tb_path=training_folder/'interpolation.json' if args.training_folder else exp/'training_file_interpolation.json';td_path=training_folder/'dynamics_screen' if args.training_folder else exp/'training_file_dynamics_screen'
    r=read(exp/'report.json');a=read(exp/'audit/report.json');b=read(exp/'interpolation.json');c=read(training_folder/'conversion.json')
    ta=read(ta_path);tb=read(tb_path)
    digest=sha(exp/'motion.npz');reference=training_folder/'reference_qpos_50fps.npz';rdigest=sha(reference)
    assert digest==r['output_sha256']==a['motion_sha256']==b['motion_sha256']==c['source_motion_sha256']
    assert rdigest==ta['motion_sha256']==tb['motion_sha256']
    for name in ['dynamics_screen','dynamics_margin30']:
        assert read(exp/name/'report.json')['motion_sha256']==digest
    assert read(td_path/'report.json')['motion_sha256']==rdigest
    with np.load(exp/'motion.npz',allow_pickle=False) as z:q=z['qpos_wxyz'];times=z['timestamps_s'];indices=z['source_frame_indices'];names=z['joint_names'].tolist()
    with np.load(reference,allow_pickle=False) as z:tq=z['qpos_wxyz'];assert np.array_equal(times,z['timestamps_s'])
    training=training_folder/f"{c['clip_id']}_G1_50fps.npz"
    assert sha(training)==c['file_hashes'][training.name]
    with np.load(training,allow_pickle=False) as z:
        assert z['joint_names'].tolist()==names
        assert np.array_equal(tq,np.c_[z['root_pos_w'],z['root_quat_w'],z['joint_pos']])
        assert all(np.isfinite(z[k]).all() for k in ['joint_pos','joint_vel','root_pos_w','root_quat_w','root_lin_vel_w','root_ang_vel_w'])
    dt=float(np.median(np.diff(times)));count=len(q);source_fps=float(r['time']['source_fps']);source_count=int(r['time']['source_frames'])
    expected=int(np.floor((source_count-1)/source_fps/dt+1e-6))+1
    motors=read(ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/model_report.json')['actuators'];limits=np.array([motors[n]['nominal_velocity_limit_rad_s'] for n in names])
    speed=np.abs(np.diff(tq[:,7:],axis=0)/dt);fraction=float((speed/limits).max())
    qerr=float(np.degrees((Rotation.from_quat(q[:,3:7],scalar_first=True).inv()*Rotation.from_quat(tq[:,3:7],scalar_first=True)).magnitude()).max())
    clock=Path(r['clock_report']);cr=read(clock)
    checks={'full_uniform_source_interval':count==expected and abs(times[0])<1e-10 and np.allclose(np.diff(times),dt) and np.allclose(indices,times*source_fps),
        'native_clock_verified':cr['status']=='native_clock_verified_120fps' and sha(clock)==r['clock_report_sha256'],
        'finite_actual_training_poses':bool(np.isfinite(tq).all()),'actual_loader_constructor_passed':bool(c['actual_reference_loader_constructor_passed']),
        'hard_joint_ranges':ta['joint_limit_violation_rad']<1e-5,'coupled_ankles':ta['coupled_tendon_violation_max']<1e-6,
        'nominal_motor_speed':fraction<=1.00001,'recorded_research_acceleration_budget_on_optimized_double':a['max_joint_acceleration_rad_s2']<=150.01,
        'converted_acceleration_within_measured_conversion_error_bound':ta['max_joint_acceleration_rad_s2']<=a['max_joint_acceleration_rad_s2']+4*float(np.abs(q[:,7:]-tq[:,7:]).max())/dt**2+.001,
        'saved_ground_within3mm':min(ta['all_mesh_min_height_m'],ta['physical_collision_min_height_m'])>=-.003,
        'saved_self_proxy_within3mm':ta['minimum_physical_and_hand_proxy_distance_m']>=-.003,
        '200hz_ground_within3mm':tb['all_mesh_min_height_m']>=-.003,'200hz_self_proxy_within3mm':tb['self_proxy_min_signed_distance_m']>=-.003}
    dyn_paths={'dynamics_screen':exp/'dynamics_screen','dynamics_margin30':exp/'dynamics_margin30','training_file_dynamics_screen':td_path};dyn={name:dynamics(folder,count,dt) for name,folder in dyn_paths.items()}
    evidence=[exp/'report.json',exp/'motion.npz',exp/'audit/report.json',exp/'interpolation.json',ta_path,tb_path,training_folder/'conversion.json',reference,training,clock]
    for folder in dyn_paths.values():evidence.extend([folder/'report.json',folder/'residuals.npz',folder/'frames.csv'])
    report={'status':'whole_clip_review_pending_engineering_admission','experiment':str(exp),'training_folder':str(training_folder),'motion_sha256':digest,'training_reference_path':str(training),'training_reference_sha256':sha(training),'training_qpos_sha256':rdigest,
        'frames':count,'fps':1/dt,'timestamp_span_s':float(times[-1]),'source_tail_below_one_output_period_s':float((source_count-1)/source_fps-times[-1]),
        'checks':checks,'format_and_kinematic_checks_passed':bool(all(checks.values())),'data_ready_for_training_trial':False,'controlled_tracking_validated':False,'policy_training_completed':False,'real_robot_validated':False,
        'nominal_motor_speed_fraction_max':fraction,'training_conversion_difference':{'root_translation_max_m':float(np.abs(q[:,:3]-tq[:,:3]).max()),'hinge_position_max_rad':float(np.abs(q[:,7:]-tq[:,7:]).max()),'root_rotation_max_deg':qerr,'interpretation':'Includes float32 time/interpolation of the pinned converter. Measured fidelity difference; actual training file is directly audited, not approved by an arbitrary floating-point error threshold.'},'actual_training_file_geometry':{'saved_floor_min_m':ta['all_mesh_min_height_m'],'interpolated_floor_min_m':tb['all_mesh_min_height_m'],'saved_self_min_m':ta['minimum_physical_and_hand_proxy_distance_m'],'interpolated_self_min_m':tb['self_proxy_min_signed_distance_m']},
        'inferred_support':ta['inferred_support'],'source_fidelity':a['tracking_table2'],'dynamics':dyn,
        'manual_review_required':['Review duration, magnitude and mechanism of remaining force/moment mismatches; diagnostic trigger values are not pass/fail laws','Review intended hand/foot support and remaining material-point hypotheses','Approve a concrete file for controlled trial separately from proven policy tracking'],
        'evidence_sha256':{str(path.resolve().relative_to(ROOT)):sha(path) for path in evidence},'code_sha256':sha(__file__)}
    if args.comparison:
        ca=read(args.comparison/'audit/report.json');report['fidelity_change_from_geometry']={body:{'mean_position_change_m':value['position_mean_m']-ca['tracking_table2'][body]['position_mean_m'],'mean_orientation_change_deg':value['orientation_mean_deg']-ca['tracking_table2'][body]['orientation_mean_deg']} for body,value in a['tracking_table2'].items()}
    report['training_conversion_difference']['same_grid_pose_identity_copy']=bool(c.get('same_grid_pose_identity_copy',False))
    if c.get('same_grid_pose_identity_copy'):
        report['training_conversion_difference']['interpretation']='Pose channels are exactfloat32 copies on the unchanged50Hz grid; pinned velocity methods are recomputed on these poses. Differences here are float32 casting, not a second pose resampling.'
    out.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,out/'producer.py');(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'frames':count,'kinematic_checks_passed':report['format_and_kinematic_checks_passed'],'failed_checks':[k for k,v in checks.items() if not v],'geometry':report['actual_training_file_geometry'],'data_ready_for_training_trial':False},indent=2))


if __name__=='__main__':main()
