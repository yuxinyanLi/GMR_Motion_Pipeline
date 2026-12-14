"""90_19: one-frame causal probes of first-stage right-arm orientation tasks.

Each probe starts from the same saved previous pose and uses identical targets.
Zeroing one orientation cost leaves the original unweighted stop rule intact.
These probes are not a corrected full motion or a parameter recommendation.
"""
import copy,csv,hashlib,json,sys
from contextlib import redirect_stdout
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import mink,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.ground_plane_limit import GroundPlaneVertexLimit


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    out=ROOT/'evaluation/diagnostics/cmu90_19_shoulder_tasks_v1';out.mkdir(exist_ok=False)
    parent=ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2'
    report=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==h for p,h in report['input_hashes'].items())
    with np.load(parent/'trace.npz',allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    previous=t['qpos_wxyz'][422];frame={n:(t['human_positions_m'][423,j].copy(),t['human_quaternions_wxyz'][423,j].copy()) for j,n in enumerate(t['human_joint_names'].tolist())}
    xml=ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml';params.ROBOT_XML_DICT['unitree_g1']=xml
    params.IK_CONFIG_DICT['smplx']['unitree_g1']=parent/'mapping.json'
    cases={};snapshots=[];detailed=[]
    for label,disabled in [('control',None),('no_stage1_shoulder_orientation','right_shoulder'),('no_stage1_elbow_orientation','right_elbow'),('no_stage1_wrist_orientation','right_wrist')]:
        with (out/(label+'.log')).open('w',encoding='utf-8') as log,redirect_stdout(log):
            s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=report['human_adapter']['height_proxy_m'],
                solver=report['config']['solver'],damping=report['config']['damping'],verbose=False,use_velocity_limit=False)
            m=s.model;geoms=[int(g) for side in ('left','right') for g in np.where(m.geom_bodyid==m.body(side+'_ankle_roll_link').id)[0] if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
            s.ik_limits.append(GroundPlaneVertexLimit(m,geoms,m.geom('floor').id,.005))
            posture=mink.PostureTask(m,cost=1.);posture.set_target(previous);s.tasks1.append(posture);s.tasks2.append(posture)
            s.configuration.update(previous)
            if disabled:s.human_body_to_task1[disabled].set_orientation_cost(0.)
            s.update_targets(copy.deepcopy(frame),offset_to_ground=False)
            def measure(phase):
                config=s.configuration;data=config.data
                for stage,tasks in [(1,s.tasks1),(2,s.tasks2)]:
                    for task in tasks:
                        error=task.compute_error(config)
                        detailed.append({'probe':label,'phase':phase,'stage':stage,'task':getattr(task,'frame_name','previous_posture'),
                            'raw_norm':float(np.linalg.norm(error)),'weighted_squared_error':float(np.square(task.cost*error).sum())})
                pitch=m.joint('right_shoulder_pitch_joint').id;yaw=m.joint('right_shoulder_yaw_joint').id
                return float(data.xaxis[pitch]@data.xaxis[yaw])
            initial_alignment=measure('before');original=mink.solve_ik;increments={1:np.zeros(m.nq),2:np.zeros(m.nq)};calls={1:0,2:0}
            def traced(config,tasks,dt,*args,**kwargs):
                st=1 if tasks is s.tasks1 else 2;calls[st]+=1;before=config.q.copy()
                v=original(config,tasks,dt,*args,**kwargs);after=before.copy();mujoco.mj_integratePos(m,after,v,dt)
                increments[st]+=after-before
                return v
            mink.solve_ik=traced
            try:q=s.retarget(copy.deepcopy(frame),offset_to_ground=False)
            finally:mink.solve_ik=original
            measure('after');snapshots.append(q)
            if label=='control':assert np.array_equal(q,t['qpos_wxyz'][423])
            names=t['robot_joint_names'].tolist();p=names.index('right_shoulder_pitch_joint')+7
            data=s.configuration.data;part_errors={}
            for body,human in [('right_shoulder_yaw_link','right_shoulder'),('right_elbow_link','right_elbow'),('right_wrist_yaw_link','right_wrist'),('left_wrist_yaw_link','left_wrist')]:
                pos,quat=s.scaled_human_data[human];bid=m.body(body).id
                part_errors[body]={'position_error_m':float(np.linalg.norm(data.xpos[bid]-pos)),
                    'orientation_error_deg':float(np.degrees((Rotation.from_quat(quat,scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude()))}
            floor=m.geom('floor').id;normal=data.geom_xmat[floor].reshape(3,3)[:,2];dist=[]
            for g in geoms:
                mesh=m.geom_dataid[g];a=m.mesh_vertadr[mesh];n=m.mesh_vertnum[mesh]
                dist.append(float((m.mesh_vert[a:a+n]@(data.geom_xmat[g].reshape(3,3).T@normal)).min()+(data.geom_xpos[g]-data.geom_xpos[floor])@normal))
            cases[label]={'disabled_stage1_orientation':disabled,'raw_stop_rule_unchanged':True,
                'pitch_total_deg':float(np.degrees(q[p]-previous[p])),
                'stage1_pitch_deg':float(np.degrees(increments[1][p])),'stage2_pitch_deg':float(np.degrees(increments[2][p])),
                'max_joint_step_deg':float(np.degrees(np.abs(q[7:]-previous[7:])).max()),
                'stage_calls':calls,'initial_pitch_yaw_axis_dot':initial_alignment,'part_errors':part_errors,'foot_mesh_min_clearance_m':min(dist),
                'pitch_previous_deg':float(np.degrees(previous[p])),'pitch_range_deg':np.degrees(m.joint('right_shoulder_pitch_joint').range).tolist()}
        print(label,json.dumps(cases[label]),flush=True)
    np.savez_compressed(out/'qpos.npz',previous_qpos_wxyz=previous,probe_qpos_wxyz=np.stack(snapshots),probe_names=np.array(list(cases)))
    with (out/'task_errors.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(detailed[0]));w.writeheader();w.writerows(detailed)
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'code_sha256':sha(__file__),
        'question':'Which first-stage orientation task is necessary for the saved shoulder excursion in this fixed frame?',
        'parent_run':str(parent.relative_to(ROOT)),'input_hashes':report['input_hashes'],'parent_source_hashes':report['parent_input_hashes'],
        'parent_trace_sha256':sha(parent/'trace.npz'),'parent_report_sha256':sha(parent/'report.json'),
        'time':report['time'],'conventions':report['conventions'],'gmr_commit':report['gmr_commit'],
        'output_interval':[422,423],'source_interval':[844,846],'cases':cases,'control_bit_exact':True,
        'limitations':['Single-frame counterfactuals from the same previous pose, not a full-motion correction',
            'Zero cost keeps the disabled task in the unweighted upstream stop norm',
            'No source/robot/model changes, no smoothing, training or visualization',
            'Sensitivity to removing a task does not alone prove a mapping error']}
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
