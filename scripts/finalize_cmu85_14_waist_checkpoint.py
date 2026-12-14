"""Preserve an operator-stopped 85_14 checkpoint; never assert convergence."""
import argparse,copy,csv,hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/diagnostics/cmu85_14_waist_load_selected_20261214_v1')
    opts=parser.parse_args()
    exp=ROOT/'evaluation/diagnostics/cmu85_14_waist_load_smooth_20261214_v2'
    seed=ROOT/'evaluation/diagnostics/cmu85_14_training_forcefit_full_v3'
    out=opts.output.resolve();out.relative_to(ROOT);out.mkdir(exist_ok=False)
    args=read(exp/'arguments.json');wa=read(exp/'waist_arguments.json');r=copy.deepcopy(read(seed/'report.json'))
    for p in exp.glob('*.py'):shutil.copyfile(p,out/p.name)
    shutil.copyfile(__file__,out/'finalizer.py');shutil.copyfile(exp/'arguments.json',out/'arguments.json');shutil.copyfile(exp/'waist_arguments.json',out/'waist_arguments.json')
    shutil.copyfile(opts.checkpoint or exp/'checkpoint.npz',out/'selected_checkpoint.npz')
    with np.load(out/'selected_checkpoint.npz',allow_pickle=False) as z:q=z['qpos_wxyz'];times=z['timestamps_s'];indices=z['source_frame_indices'];history=json.loads(str(z['history_json']));iteration=int(z['iteration'])
    with np.load(seed/'motion.npz',allow_pickle=False) as z:names=z['joint_names'];assert np.array_equal(times,z['timestamps_s']) and np.array_equal(indices,z['source_frame_indices'])
    assert q.shape==(1237,36) and len(history)==iteration+1 and all(h['accepted'] for h in history)
    dt=float(np.median(np.diff(times)));step=np.degrees(abs(np.diff(q[:,7:],axis=0)));k,j=np.unravel_index(step.argmax(),step.shape)
    summary={'max_joint_step_deg':float(step.max()),'peak_joint':str(names[j]),'peak_source_pair':indices[k:k+2].tolist(),'right_shoulder_pitch_max_step_deg':float(step[:,names.tolist().index('right_shoulder_pitch_joint')].max()),'left_shoulder_pitch_max_step_deg':float(step[:,names.tolist().index('left_shoulder_pitch_joint')].max()),'selected_window_max_velocity_rad_s':float(abs(np.diff(q[:,7:],axis=0)/dt).max()),'selected_window_max_acceleration_rad_s2':float(abs(np.diff(q[:,7:],n=2,axis=0)/dt**2).max())}
    np.savez_compressed(out/'motion.npz',qpos_wxyz=q,timestamps_s=times,source_frame_indices=indices,joint_names=names)
    settings=r['settings'];settings.update(iterations=args['iterations'],free_start=True,free_end=True,trust_radius=args['trust_radius'],qp_max_iter=args['qp_max_iter'],qp_eps=args['qp_eps'],geometry_tolerance_m=args['geometry_tolerance_m'],qp_objective_scale=wa['qp_scale'],reference_cost=[wa['root_reference_cost']]*6+[.01]*29)
    with (seed/'dynamics_screen/frames.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    frames=[int(row['frame']) for row in rows if row['candidate_contact_bodies'] and all('ankle_roll_link' in b for b in row['candidate_contact_bodies'].split(';'))]
    termination={'status':'checkpoint_selected_from_operator_stopped_run','accepted_updates_in_selected_checkpoint':len(history),'requested_updates':args['iterations'],'reason':'Independent audit reduced jitter but worsened unsupported whole-body force residual. Stop this soft-objective run within the user-authorized compromise budget and review the explicitly selected accepted checkpoint; not convergence.','complete_source_experiment':str(exp.relative_to(ROOT)),'selected_checkpoint_source':str((opts.checkpoint or exp/'checkpoint.npz').resolve().relative_to(ROOT))}
    (out/'termination_record.json').write_text(json.dumps(termination,indent=2),encoding='utf-8')
    r.pop('force_fit_extension',None)
    r.update(created_at_utc=datetime.now(timezone.utc).isoformat(),status='operator_selected_checkpoint_pending_whole_clip_review',training_eligible=False,data_ready_for_training_trial=False,
        code_sha256=sha(out/'producer.py'),optimizer_sha256=sha(out/'optimizer.py'),report_writer_sha256=sha(out/'finalizer.py'),
        source_experiment=str(exp.relative_to(ROOT)),seed_path=str((seed/'motion.npz').relative_to(ROOT)),seed_sha256=sha(seed/'motion.npz'),seed_summary=read(seed/'report.json')['candidate'],
        window_output_frames=[0,1236],boundaries='Full clip initial and final poses optimized; no frame removed',candidate=summary,iterations=history,termination=termination,
        jacobian_finite_difference_max_abs_error=None,jacobian_validation='Producer gate passed before the accepted QPs; exact scalar not persisted before operator stop',
        method='Independent training adaptation: full-body jerk regularization and foot-supported necessary waist effort objective with geometry/contact constraints',
        objective='Original mapped stage2 goals, explicit geometry/model/contact constraints, whole-coordinate jerk and necessary waist effort soft objectives',
        waist_load_extension=dict(wa,frames=frames,global_frames=frames,joint_names=['waist_yaw_joint','waist_roll_joint','waist_pitch_joint'],nominal_effort_limits_nm=[88.,50.,50.],wrapper_sha256=sha(out/'waist_load_wrapper.py'),module_sha256=sha(out/'required_joint_effort.py'),derivative_validation='Passed producer gate before optimization; numeric scalar not persisted',first_qp_snapshot=str((exp/'first_qp.npz').relative_to(ROOT)),first_qp_sha256=sha(exp/'first_qp.npz'),limitations=['Necessary effort objective uses frozen seed foot-only frames; final contacts must be recomputed','Root offset jerk is not actual angular jerk','Not exact dynamics or policy validation']),
        output_sha256=sha(out/'motion.npz'))
    r['input_hashes'].update({str((seed/'motion.npz').relative_to(ROOT)):sha(seed/'motion.npz'),str((out/'selected_checkpoint.npz').relative_to(ROOT)):sha(out/'selected_checkpoint.npz')})
    r['runtime_module_hashes']={name:sha(out/('optimizer.py' if name=='temporal_ik.py' else name)) for name in r['runtime_module_hashes']}
    r['limitations'].append('Selected after operator stop; full clip not automatically admitted, and any curated subset needs separate endpoint-rate review')
    (out/'report.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'accepted_updates':len(history),'frames':len(q),'training_eligible':False},indent=2))

if __name__=='__main__':main()
