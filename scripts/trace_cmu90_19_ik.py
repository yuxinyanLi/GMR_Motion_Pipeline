"""Reproduce a saved 90_19 window and trace the two IK stages, no tuning.

This restarts from a saved preceding output pose, checks exact reproduction,
and records integration increments within each solver call. No upstream edits.
"""
import copy
import csv
from contextlib import redirect_stdout
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import mink,mujoco,numpy as np
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.ground_plane_limit import GroundPlaneVertexLimit


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    out=ROOT/'evaluation/diagnostics/cmu90_19_stage_trace_v1';out.mkdir(exist_ok=False)
    run=ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2'
    r=json.loads((run/'report.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==h for p,h in r['input_hashes'].items())
    with np.load(run/'trace.npz',allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    start,end=414,430
    params.ROBOT_XML_DICT['unitree_g1']=ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'
    params.IK_CONFIG_DICT['smplx']['unitree_g1']=run/'mapping.json'
    details=[];frame_rows=[];iteration_q=[];stage=0;index=start;iteration=0
    with (out/'solver.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
        s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=r['human_adapter']['height_proxy_m'],
            solver=r['config']['solver'],damping=r['config']['damping'],verbose=False,use_velocity_limit=False)
        m=s.model;geoms=[int(g) for side in ('left','right') for g in np.where(m.geom_bodyid==m.body(side+'_ankle_roll_link').id)[0] if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
        s.ik_limits.append(GroundPlaneVertexLimit(m,geoms,m.geom('floor').id,.005))
        posture=mink.PostureTask(m,cost=r['profile']['posture_cost']);s.tasks1.append(posture);s.tasks2.append(posture)
        s.configuration.update(t['qpos_wxyz'][start-1])
        original=mink.solve_ik;names=t['robot_joint_names'].tolist();pitch=names.index('right_shoulder_pitch_joint')+7
        def traced(configuration,tasks,dt,*args,**kwargs):
            nonlocal stage,iteration
            stage=1 if tasks is s.tasks1 else 2;iteration+=1
            before=configuration.q.copy()
            before_errors=[float(np.linalg.norm(task.compute_error(configuration))) for task in tasks]
            velocity=original(configuration,tasks,dt,*args,**kwargs)
            after=before.copy();mujoco.mj_integratePos(m,after,velocity,dt)
            row={'output_frame':index,'source_frame':int(t['source_frame_indices'][index]),'time_s':float(t['timestamps_s'][index]),
                'stage':stage,'call_in_frame':iteration,'right_shoulder_pitch_increment_deg':float(np.degrees(after[pitch]-before[pitch])),
                'max_joint_increment_deg':float(np.degrees(np.abs(after[7:]-before[7:])).max()),
                'unweighted_task_error_norm_before':float(np.linalg.norm(before_errors))}
            details.append(row);iteration_q.append(after)
            return velocity
        mink.solve_ik=traced
        poses=[]
        try:
            for index in range(start,end+1):
                previous=s.configuration.q.copy();posture.set_target(previous);iteration=0
                frame={n:(t['human_positions_m'][index,j].copy(),t['human_quaternions_wxyz'][index,j].copy()) for j,n in enumerate(t['human_joint_names'].tolist())}
                pose=s.retarget(copy.deepcopy(frame),offset_to_ground=False);poses.append(pose)
                rows=[v for v in details if v['output_frame']==index]
                frame_rows.append({'output_frame':index,'source_frame':int(t['source_frame_indices'][index]),
                    'time_s':float(t['timestamps_s'][index]),'right_shoulder_pitch_total_deg':float(np.degrees(pose[pitch]-previous[pitch])),
                    'stage1_pitch_sum_deg':sum(v['right_shoulder_pitch_increment_deg'] for v in rows if v['stage']==1),
                    'stage2_pitch_sum_deg':sum(v['right_shoulder_pitch_increment_deg'] for v in rows if v['stage']==2),
                    'stage1_calls':sum(v['stage']==1 for v in rows),'stage2_calls':sum(v['stage']==2 for v in rows)})
        finally:mink.solve_ik=original
    poses=np.stack(poses);error=float(np.abs(poses-t['qpos_wxyz'][start:end+1]).max())
    # A restarted window may differ below floating-point precision; report exactness explicitly.
    assert error<1e-9,'Window reproduction failed; do not interpret trace as the saved run'
    for name,rows in [('iterations.csv',details),('frames.csv',frame_rows)]:
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(out/'trace.npz',qpos_wxyz=poses,iteration_qpos_wxyz=np.stack(iteration_q),source_frame_indices=t['source_frame_indices'][start:end+1])
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'question':'Which IK stage produces the saved shoulder peak, with all inputs and parameters fixed?',
        'code_sha256':sha(__file__),'parent_run':str(run.relative_to(ROOT)),'parent_report_sha256':sha(run/'report.json'),'parent_trace_sha256':sha(run/'trace.npz'),
        'mapping_sha256':sha(run/'mapping.json'),'ground_limit_code_sha256':sha(ROOT/'motion_pipeline/ground_plane_limit.py'),
        'gmr_commit':r['gmr_commit'],'input_hashes':r['input_hashes'],'inherited_source_hashes':r['parent_input_hashes'],
        'time':r['time'],'conventions':r['conventions'],'window_output_frames':[start,end],
        'window_restart_previous_output_frame':start-1,'max_reproduction_abs_error':error,'bit_exact_reproduction':bool(np.array_equal(poses,t['qpos_wxyz'][start:end+1])),
        'peak_interval':next(row for row in frame_rows if row['output_frame']==423),
        'limitations':['Diagnostic window only; no motion trimming, full candidate, tuning, video or training',
            'Stage attribution alone does not establish why that stage chooses the configuration',
            'Solver integration dt is not the output sample interval','No change to original solver code or previous outputs']}
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result['peak_interval'],indent=2));print('max reproduction error',error)


if __name__=='__main__':main()
