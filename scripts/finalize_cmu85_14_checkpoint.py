"""Package the explicitly stopped, independently audited 85_14 checkpoint.

This records an operator-selected research checkpoint, never solver convergence
or training acceptance. Numerical producer and report-writer hashes are separate.
"""
from datetime import datetime,timezone
import copy,hashlib,json,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    exp=ROOT/'evaluation/diagnostics/cmu85_14_subframe_v1'
    selected=exp/'inspection_checkpoint';prior=ROOT/'evaluation/diagnostics/cmu85_14_temporal_v2'
    out=ROOT/'evaluation/diagnostics/cmu85_14_subframe_selected_v1'
    termination=json.loads((exp/'termination_record.json').read_text(encoding='utf-8-sig'))
    assert termination['status']=='owned_experiment_stopped_by_operator'
    proof=json.loads((selected/'provenance.json').read_text())
    assert proof['checkpoint_sha256']==sha(selected/'checkpoint.npz') and proof['motion_sha256']==sha(selected/'motion.npz')
    for name in ['audit/report.json','interpolation.json']:
        assert json.loads((selected/name).read_text())['motion_sha256']==proof['motion_sha256']
    audit=json.loads((selected/'audit/report.json').read_text());between=json.loads((selected/'interpolation.json').read_text())
    assert audit['all_mesh_min_height_m']>=0 and not audit['negative_proxy_distance_frames']
    assert between['all_mesh_min_height_m']>=0 and between['self_proxy_min_signed_distance_m']>=0
    with np.load(selected/'checkpoint.npz',allow_pickle=False) as z:
        q=z['qpos_wxyz'];times=z['timestamps_s'];indices=z['source_frame_indices'];history=json.loads(str(z['history_json']));iteration=int(z['iteration'])
    with np.load(selected/'motion.npz',allow_pickle=False) as z:assert np.array_equal(q,z['qpos_wxyz'])
    r=copy.deepcopy(json.loads((prior/'report.json').read_text()));parent=ROOT/r['parent_run']
    with np.load(parent/'trace.npz',allow_pickle=False) as z:names=z['robot_joint_names'];assert np.array_equal(indices,z['source_frame_indices'])
    assert q.shape==(1485,36) and iteration==3 and len(history)==4
    out.mkdir(parents=True,exist_ok=False)
    for path in exp.glob('*.py'):shutil.copyfile(path,out/path.name)
    shutil.copyfile(__file__,out/'finalizer.py');shutil.copyfile(exp/'termination_record.json',out/'termination_record.json');shutil.copyfile(selected/'checkpoint.npz',out/'selected_checkpoint.npz')
    assert sha(out/'producer.py')==r['code_sha256'] and sha(out/'optimizer.py')==r['optimizer_sha256']
    assert all(sha(out/name)==digest for name,digest in r['runtime_module_hashes'].items())
    dt=float(np.median(np.diff(times)));step=np.degrees(np.abs(np.diff(q[:,7:],axis=0)));k,j=np.unravel_index(step.argmax(),step.shape)
    summary={'max_joint_step_deg':float(step.max()),'peak_joint':str(names[j]),'peak_source_pair':indices[k:k+2].tolist(),
        'right_shoulder_pitch_max_step_deg':float(step[:,names.tolist().index('right_shoulder_pitch_joint')].max()),
        'left_shoulder_pitch_max_step_deg':float(step[:,names.tolist().index('left_shoulder_pitch_joint')].max()),
        'selected_window_max_velocity_rad_s':float(np.abs(np.diff(q[:,7:],axis=0)/dt).max()),
        'selected_window_max_acceleration_rad_s2':float(np.abs(np.diff(q[:,7:],n=2,axis=0)/dt**2).max())}
    np.savez_compressed(out/'motion.npz',qpos_wxyz=q,source_frame_indices=indices,timestamps_s=times,joint_names=names)
    r.update(created_at_utc=datetime.now(timezone.utc).isoformat(),status='operator_selected_audited_checkpoint_not_solver_convergence',training_eligible=False,
        question='Can targeted subframe constraints remove 85_14 interpolation penetrations while retaining the complete original time grid?',
        seed_path=str((prior/'motion.npz').relative_to(ROOT)),seed_sha256=sha(prior/'motion.npz'),seed_summary=r['candidate'],candidate=summary,
        iterations=history,termination=termination,selected_checkpoint_sha256=sha(out/'selected_checkpoint.npz'),source_experiment=str(exp.relative_to(ROOT)),
        report_writer_sha256=sha(__file__),jacobian_finite_difference_max_abs_error=None,
        jacobian_validation='Producer checks its Jacobian before optimization; exact error scalar was not persisted in the checkpoint',output_sha256=sha(out/'motion.npz'))
    r['settings']['iterations']=12
    r['subframe_geometry']={'subdivisions':4,'refinement_report':str((prior/'interpolation.json').relative_to(ROOT)),'refinement_report_sha256':sha(prior/'interpolation.json'),
        'intervals':json.loads((prior/'interpolation.json').read_text())['refinement_intervals_with_two_frame_neighbors'],'module_sha256':sha(out/'subframe_geometry.py')}
    r['limitations'].append('Selected after four accepted updates by independent whole-clip geometry audit; remaining requested optimization iterations were stopped and do not imply convergence')
    (out/'report.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'selected_iteration':iteration,'accepted_updates':len(history),'frames':len(q),'candidate':summary,'training_eligible':False},indent=2))


if __name__=='__main__':main()
