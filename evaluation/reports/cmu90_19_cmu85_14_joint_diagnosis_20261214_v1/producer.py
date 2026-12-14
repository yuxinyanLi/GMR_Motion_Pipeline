"""Hash-bound joint diagnosis of the two CURRENT complete G1 references.

Read-only source inspection and necessary-effort calculation; no optimization,
resampling, visualization, training, source rewriting or admission override.
"""
import csv,hashlib,json,sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from motion_pipeline.trajectory_rates import generalized_rates

OUT=Path(__file__).parent
CASES=[('90_19','01_run_up_backflip','run_20261213_training_adapt_trial_v2'),
       ('85_14','06_multiple_backflips','run_20261214_full_balanced_trial_v1')]
CATEGORIES=[
 ('C01','完整性与时间基准'),('C02','格式、四元数与参考加载'),
 ('C03','关节范围、耦合踝与标称速度'),('C04','地面几何（保存帧与200Hz）'),
 ('C05','自碰代理几何（保存帧与200Hz）'),('C06','动作平顺性与快速变化'),
 ('C07','足部候选支撑时必要腰力矩'),('C08','接触、腾空与根受力残差'),
 ('C09','全身动作还原的正式人工验收'),('C10','动作语义标签'),
 ('C11','闭环跟踪与策略训练'),('C12','实机验证')]

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def csv_write(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def runs(mask,times,values,event,motion):
    indices=np.flatnonzero(mask);result=[];dt=float(np.median(np.diff(times)))
    for group in np.split(indices,np.where(np.diff(indices)>1)[0]+1):
        if not len(group):continue
        peak=int(group[np.argmax(values[group])])
        result.append({'motion_id':motion,'event':event,'first_frame_0based':int(group[0]),
            'last_frame_0based':int(group[-1]),'first_time_s':float(times[group[0]]),
            'last_time_s':float(times[group[-1]]),'samples':len(group),
            'timestamp_span_s':float(times[group[-1]]-times[group[0]]),
            'sample_coverage_s':float(len(group)*dt),'peak_frame_0based':peak,
            'peak_time_s':float(times[peak]),'peak_value':float(values[peak])})
    return result

def main():
    if (OUT/'summary.json').exists():raise FileExistsError('Preserve this snapshot; use a new report version')
    model_path=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml'
    model=mujoco.MjModel.from_xml_path(str(model_path));data=mujoco.MjData(model)
    waist_names=['waist_yaw_joint','waist_roll_joint','waist_pitch_joint'];dofs=[];qids=[];limits=[]
    for name in waist_names:
        joint=model.joint(name).id;dofs.append(int(model.jnt_dofadr[joint]));qids.append(int(model.jnt_qposadr[joint]))
        actuator=next(i for i in range(model.nu) if model.actuator_trnid[i,0]==joint)
        limits.append(float(max(abs(model.actuator_forcerange[actuator]))*abs(model.actuator_gear[actuator,0])))
    limits=np.array(limits);clips=[];all_events=[];ledger=[];evidence={}
    for mid,category,version in CASES:
        motion='cmu:'+mid;bundle=ROOT/f'projects/{category}/outputs/unitree_g1/cmu_{mid}/{version}'
        integrity=read(bundle/'integrity.json')
        assert all(sha(bundle/k)==v for k,v in integrity.items())
        profile=read(bundle/'profile.json');review=read(bundle/'trial_review.json');admission=read(bundle/'admission.json');report=read(bundle/'report.json')
        reference=bundle/f'supermimic_reference/cmu{mid}_G1_50fps.npz';poses=bundle/'supermimic_reference/reference_qpos_50fps.npz'
        audit=read(bundle/'training_file_audit.json');between=read(bundle/'training_file_interpolation_audit.json')
        force_dir=bundle/'supermimic_reference/dynamics_screen';force=read(force_dir/'report.json')
        assert sha(reference)==review['training_reference_sha256']==admission['training_reference_sha256']
        assert sha(poses)==audit['motion_sha256']==between['motion_sha256']==force['motion_sha256']
        assert sha(model_path)==audit['robot_model_sha256']==force['model_sha256']
        with np.load(poses,allow_pickle=False) as z:
            q=z['qpos_wxyz'].astype(float);times=z['timestamps_s'].copy();native=z['source_frame_indices'].copy();names=z['joint_names'].tolist()
        with np.load(reference,allow_pickle=False) as z:
            assert np.array_equal(q,np.c_[z['root_pos_w'],z['root_quat_w'],z['joint_pos']])
            assert z['fps'].item()==50 and z['joint_names'].tolist()==names
        n=len(q);dt=float(np.median(np.diff(times)))
        with (force_dir/'frames.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        assert len(rows)==n and all(int(row['frame'])==i and abs(float(row['time_s'])-times[i])<1e-8 for i,row in enumerate(rows))
        residual=np.load(force_dir/'residuals.npz',allow_pickle=False)['normalized_generalized_residual']
        assert residual.shape==(n,35) and np.isfinite(residual).all() and force['solved_frames']==n and not force['unsolved_frames']
        maximum=abs(residual).max(axis=1);root_force=np.linalg.norm(residual[:,:3],axis=1);root_moment=np.linalg.norm(residual[:,3:6],axis=1)
        no_contact=np.array([not row['candidate_contact_bodies'] for row in rows])
        foot=np.array([bool(row['candidate_contact_bodies']) and all('ankle_roll_link' in body for body in row['candidate_contact_bodies'].split(';')) for row in rows])
        v,a=generalized_rates(q,dt);required=[]
        for i in range(n):
            data.qpos[:]=q[i];data.qvel[:]=v[i];mujoco.mj_forward(model,data)
            inertia=np.zeros(model.nv);mujoco.mj_mulM(model,data,inertia,a[i])
            required.append((inertia+data.qfrc_bias-data.qfrc_passive)[dofs].copy())
        required=np.array(required);fraction=abs(required)/limits;waist_fraction=fraction.max(axis=1)
        over=foot&(waist_fraction>1.00001);jerk=np.diff(q[:,qids],n=3,axis=0)/dt**3
        np.savez_compressed(OUT/f'cmu{mid}_necessary_waist_effort.npz',required_nm=required,nominal_effort_limits_nm=limits,
            foot_only_candidate_support=foot,timestamps_s=times,source_frame_indices=native,overlimit_mask=over)
        events=[]
        masks={}
        for threshold in [.25,.5,1.]:
            masks[f'force_component_over_{threshold:g}']=maximum>threshold
            events+=runs(maximum>threshold,times,maximum,f'force_component_over_{threshold:g}',motion)
        for key,mask,values in [('root_force_norm_over_1BW',root_force>1.,root_force),
                ('no_contact_and_force_component_over_0.5',no_contact&(maximum>.5),maximum),
                ('foot_only_waist_over_nominal',over,waist_fraction)]:
            masks[key]=mask;events+=runs(mask,times,values,key,motion)
        all_events.extend(events)
        frame_flags=[]
        for i in range(n):
            frame_flags.append({'motion_id':motion,'frame_0based':i,'time_s':float(times[i]),'native_source_frame':float(native[i]),
                'candidate_contact_bodies':rows[i]['candidate_contact_bodies'],'force_component_max':float(maximum[i]),
                'root_force_norm_over_BW':float(root_force[i]),'root_moment_norm_over_BW_halfmeter':float(root_moment[i]),
                'foot_only_candidate_support':bool(foot[i]),'waist_required_fraction_if_foot_only':float(waist_fraction[i]) if foot[i] else '',
                'foot_only_waist_over_nominal':bool(over[i]),'no_contact_and_force_component_over_0_5':bool(no_contact[i] and maximum[i]>.5)})
        csv_write(OUT/f'cmu{mid}_frame_flags.csv',frame_flags)
        peak=int(np.argmax(maximum));waist_peak=int(np.argmax(np.where(foot,waist_fraction,-np.inf)))
        clip={'motion_id':motion,'bundle':rel(bundle),'numerical_experiment':profile['experiment'],
            'training_reference':rel(reference),'training_reference_sha256':sha(reference),'training_qpos_sha256':sha(poses),
            'bundle_integrity_sha256':sha(bundle/'integrity.json'),'source_motion_sha256':report['source']['sha256'],
            'raw_source_description':report['source']['description'],'source_semantics_reviewed':False,
            'human_input_variant':report.get('human_input_variant',{}),'frames':n,'fps':50,'timestamp_span_s':float(times[-1]-times[0]),'video_equivalent_duration_s':n/50,
            'original_source_frames':int(report['time']['source_frames']),'source_fps':float(report['time']['source_fps']),
            'native_source_frame_first_last':native[[0,-1]].tolist(),'format_and_kinematic_checks':review['checks'],
            'geometry':{'saved_visual_floor_min_m':audit['all_mesh_min_height_m'],'saved_physical_floor_min_m':audit['physical_collision_min_height_m'],
                '200hz_floor_min_m':between['all_mesh_min_height_m'],'saved_self_proxy_min_m':audit['minimum_physical_and_hand_proxy_distance_m'],
                '200hz_self_proxy_min_m':between['self_proxy_min_signed_distance_m'],
                'saved_floor_below_minus1mm_frames':audit['mesh_below_minus1mm_frames'],
                'saved_configured_self_contact_frames':audit['configured_self_contact_frames'],
                'negative_self_interpolation_intervals':between['negative_distance_intervals'],
                'self_below_minus1mm_interpolation_samples':between['self_below_minus1mm_samples'],
                'deepest_self_interpolation':between['self_min_at'],'sampled_200hz_total_frames':n+between['extra_samples']},
            'ranges_and_rates':{'maximum_joint_range_excess_rad':audit['joint_limit_violation_rad'],'maximum_tendon_excess':audit['coupled_tendon_violation_max'],
                'tendon_violating_frames':audit['coupled_tendon_violating_frames'],'nominal_speed_fraction_max':review['nominal_motor_speed_fraction_max'],
                'maximum_joint_step_deg':audit['max_joint_step_deg'],'maximum_joint_speed_rad_s':audit['max_joint_velocity_rad_s'],
                'maximum_joint_acceleration_rad_s2':audit['max_joint_acceleration_rad_s2'],'waist_jerk_rms_rad_s3':np.sqrt(np.mean(jerk*jerk,axis=0)).tolist()},
            'forces':{'solved_frames':force['solved_frames'],'missing_frames':len(force['unsolved_frames']),
                'median_max_component':float(np.median(maximum)),'p95_max_component':float(np.percentile(maximum,95)),
                'maximum_component':float(maximum.max()),'peak_frame_0based':peak,'peak_time_s':float(times[peak]),
                'root_force_norm_max_over_BW':float(root_force.max()),'root_moment_norm_max_over_BW_halfmeter':float(root_moment.max()),
                'no_candidate_contact_frames':int(no_contact.sum()),'nominal_fit_motor_saturation_frames':sum(float(row['motor_effort_fraction_max'])>=.9999 for row in rows),
                'flag_frame_counts':{key:int(mask.sum()) for key,mask in masks.items()},
                'flag_union_frame_count':int(np.any(np.stack(list(masks.values())),axis=0).sum()),
                'margin30_on_optimized_double':{'motion_sha256':read(bundle/'dynamics_margin30.json')['motion_sha256'],
                    'maximum_component':read(bundle/'dynamics_margin30.json')['residual_max'],'note':'Optimized double trajectory, not exact float32 training file; separate sensitivity evidence'}},
            'waist':{'joint_names':waist_names,'nominal_effort_limits_nm':limits.tolist(),'foot_only_candidate_frames':int(foot.sum()),
                'foot_only_overlimit_frames':int(over.sum()),'overlimit_percent_of_all_frames':float(over.mean()*100),
                'foot_only_required_abs_peak_nm':abs(required[foot]).max(axis=0).tolist() if foot.any() else None,
                'foot_only_maximum_fraction':float(waist_fraction[foot].max()) if foot.any() else None,
                'peak_frame_0based':waist_peak,'peak_time_s':float(times[waist_peak]),
                'overlimit_runs':runs(over,times,waist_fraction,'foot_only_waist_over_nominal',motion)},
            'fidelity':review['source_fidelity'],'admission_snapshot':{'decision':admission['decision'],
                'admission_level':admission.get('admission_level'),'rationale':admission['rationale'],'remaining_risks':admission['remaining_risks']},
            'controlled_tracking_validated':False,'policy_training_completed':False,'real_robot_validated':False,
            'reporting_scope':'Current complete training file; exploratory trial candidate, not quality-certified formal training data or exact dynamics pass'}
        checked=['C01','C02','C03','C04'];open_ids=['C06','C08'];unverified=['C09','C10','C11','C12']
        (open_ids if between['self_proxy_min_signed_distance_m']<0 else checked).append('C05')
        (open_ids if over.any() else checked).append('C07')
        descriptions={
            'C01':f'{n}帧/50Hz，时间跨度{times[-1]:.2f}s；完整来源网格通过',
            'C02':'实际固定参考加载器通过；wxyz与29关节顺序已核对',
            'C03':f'最大范围数值超差{audit["joint_limit_violation_rad"]:.3g}rad，耦合踝超差{audit["coupled_tendon_violation_max"]:.3g}；标称速度比例{review["nominal_motor_speed_fraction_max"]:.3f}',
            'C04':f'保存视觉面最低{audit["all_mesh_min_height_m"]*1000:.3f}mm，200Hz最低{between["all_mesh_min_height_m"]*1000:.3f}mm',
            'C05':f'200Hz最小凸代理间隙{between["self_proxy_min_signed_distance_m"]*1000:.3f}mm；负间隙区间数{len(between["negative_distance_intervals"])}',
            'C06':f'最大关节步长{audit["max_joint_step_deg"]:.3f}deg/20ms；jerk仅作比较，无通用合格线',
            'C07':f'足部候选支撑{int(foot.sum())}帧中{int(over.sum())}帧必要腰力矩超过标称；不适用于手撑候选',
            'C08':f'受力分量峰值{maximum.max():.3f}；无候选接触{int(no_contact.sum())}帧（本身不等于错误）',
            'C09':'有目标位置/朝向误差统计与用户视觉反馈，尚无逐项全身还原正式验收',
            'C10':f'原描述{report["source"]["description"]}；候选文件夹名不等于已审核动作标签',
            'C11':'未运行真实闭环跟踪或策略训练；离线力分配饱和不是电机实测饱和',
            'C12':'未进行实机验证，当前阶段也不作实机可执行承诺'}
        for code,label in CATEGORIES:
            state='已核验' if code in checked else '仍需处理或验证' if code in open_ids else '未验证'
            ledger.append({'motion_id':motion,'category_id':code,'category':label,'state':state,
                'priority':'重点' if code in ['C07','C08'] and code in open_ids else '关注' if code in open_ids else '记录',
                'evidence_summary':descriptions[code],'training_reference_sha256':sha(reference),
                'bundle':rel(bundle),'training_file_audit':rel(bundle/'training_file_audit.json'),
                'training_file_dynamics':rel(force_dir/'report.json')})
        clip['check_item_counts']=dict(Counter(row['state'] for row in ledger if row['motion_id']==motion))
        clips.append(clip)
        important=[bundle/'integrity.json',bundle/'report.json',bundle/'profile.json',bundle/'admission.json',reference,poses,
            bundle/'trial_review.json',bundle/'training_file_audit.json',bundle/'training_file_interpolation_audit.json',
            force_dir/'report.json',force_dir/'frames.csv',force_dir/'residuals.npz',bundle/'dynamics_margin30.json']
        for path in important:evidence[rel(path)]=sha(path)
    assert len(ledger)==24 and len(clips)==2
    csv_write(OUT/'problem_statistics.csv',ledger)
    csv_write(OUT/'diagnostic_events.csv',all_events)
    write(OUT/'summary.json',{'status':'current_complete_motion_joint_diagnosis','created_at_utc':datetime.now(timezone.utc).isoformat(),
        'clips':clips,'category_definitions':[{'id':a,'name':b} for a,b in CATEGORIES],
        'check_item_counts_total':dict(Counter(row['state'] for row in ledger)),
        'counting_note':'12 categories per motion,24 review items; not24 distinct faults. Diagnostic masks overlap; counts must not be summed as unique bad frames.',
        'waist_effort_scope':'M*qacc+bias-passive; necessary effort only under the selected foot-only candidate support assumption. Other contact configurations need force allocation.',
        'threshold_notes':{'force_component_0_25_0_5_1':'Uncalibrated diagnosis triggers, not trainability laws',
            'nominal_waist_fraction_1_00001':'Nominal model bound plus numerical tolerance, conditional on foot-only support',
            'sample_coverage':'N/FPS; timestamp span=(N-1)/FPS for consecutive frames, neither proves continuous-time duration'},
        'shared_robot_model':rel(model_path),'shared_robot_model_sha256':sha(model_path),'body_weight_N':float(model.body_mass.sum()*-model.opt.gravity[2]),
        'producer_sha256':sha(Path(__file__)),'rates_module_sha256':sha(ROOT/'motion_pipeline/trajectory_rates.py'),
        'evidence_sha256':evidence,'no_source_mutation_or_new_optimization':True})
    for name,digest in evidence.items():assert sha(ROOT/name)==digest
    write(OUT/'integrity.json',{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='integrity.json'})
    for clip in clips:
        print(json.dumps({'motion':clip['motion_id'],'counts':clip['check_item_counts'],'waist':clip['waist'],
            'force_counts':clip['forces']['flag_frame_counts'],'no_contact':clip['forces']['no_candidate_contact_frames']},ensure_ascii=False))

if __name__=='__main__':main()
