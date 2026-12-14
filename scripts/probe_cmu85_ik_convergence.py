"""Separate solver convergence from task conflicts at 85_14's jump.

100 solves are a diagnostic counterfactual, never a paper-method output.
Other trials retain 10 solves and vary the unpublished FrameTask LM coefficient.
"""
import copy,hashlib,json,sys
from pathlib import Path
from contextlib import redirect_stdout
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'third_party/GMR'))
import numpy as np,mink
from general_motion_retargeting import GeneralMotionRetargeting,params


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out=ROOT/'evaluation/diagnostics/cmu85_14_solver_convergence_v1';out.mkdir(parents=True,exist_ok=False)
    run=ROOT/'projects/06_multiple_backflips/outputs/unitree_g1/cmu_85_14/run_20261213_paper_training_damp50_v1';r=json.loads((run/'report.json').read_text(encoding='utf-8'));c=r['config']
    params.ROBOT_XML_DICT['unitree_g1']=ROOT/c['robot_model'];params.IK_CONFIG_DICT['smplx']['unitree_g1']=run/'mapping.json'
    with (out/'setup.log').open('w') as f,redirect_stdout(f):s=GeneralMotionRetargeting('smplx','unitree_g1',actual_human_height=r['human_adapter']['height_proxy_m'],solver=c['solver'],damping=c['damping'],verbose=False)
    with np.load(run/'trace.npz') as z:hp=z['human_positions_m'];hq=z['human_quaternions_wxyz'];hn=z['human_joint_names'].tolist();names=z['robot_joint_names'].tolist()
    with np.load(run/'raw_before_height.npz') as z:initial=z['initial_qpos_wxyz'];expected=z['qpos_wxyz']
    dt=float(s.model.opt.timestep);limits=[mink.ConfigurationLimit(s.model)];pitch=names.index('left_shoulder_pitch_joint');results={};arrays={}
    def loss(tasks):return float(sum(np.dot(t.cost*t.compute_error(s.configuration),t.cost*t.compute_error(s.configuration)) for t in tasks))
    for label,lm,cap in [('baseline10',1.,10),('diagnostic100',1.,100),('lm0p1_10',.1,10),('lm0p01_10',.01,10)]:
        for t in s.tasks1+s.tasks2:t.lm_damping=lm
        poses=[];records=[]
        # Reset each frame to the same saved initial pose, isolating direct
        # numerical effects; these are NOT a sequential corrected trajectory.
        for frame in [1307,1308,1309,1310]:
            h={n:(hp[frame,j].copy(),hq[frame,j].copy()) for j,n in enumerate(hn)};s.update_targets(copy.deepcopy(h),offset_to_ground=False);s.configuration.update(initial[frame]);stage_records=[]
            for stage,tasks in enumerate([s.tasks1,s.tasks2],1):
                start=loss(tasks);before=start
                for iteration in range(cap):
                    v=mink.solve_ik(s.configuration,tasks,dt,c['solver'],c['damping'],limits=limits);s.configuration.integrate_inplace(v,dt);after=loss(tasks);change=abs(after-before);before=after
                    if change<c['absolute_objective_change_tolerance']:break
                stage_records.append({'stage':stage,'solves':iteration+1,'objective_before':start,'objective_after':after,'last_absolute_change':change,'left_shoulder_pitch_rad':float(s.configuration.data.qpos[7+pitch])})
            pose=s.configuration.data.qpos.copy();poses.append(pose)
            if label=='baseline10':assert np.max(np.abs(pose-expected[frame]))<1e-8
            errors={n:{'position_m':float(np.linalg.norm(t.compute_error(s.configuration)[:3])),'orientation_deg':float(np.degrees(np.linalg.norm(t.compute_error(s.configuration)[3:])))} for n,t in s.human_body_to_task2.items()}
            records.append({'frame':frame,'stages':stage_records,'final_tracking':errors})
        poses=np.array(poses);arrays[label]=poses;results[label]={'lm_damping':lm,'max_solves_per_stage':cap,'frames':records,'pitch_step1308_1309_deg':float(np.degrees(abs(poses[2,7+pitch]-poses[1,7+pitch])))}
        print(label,'step',results[label]['pitch_step1308_1309_deg'],'final objectives',[x['stages'][1]['objective_after'] for x in records],flush=True)
    np.savez_compressed(out/'poses.npz',frame_indices=np.array([1307,1308,1309,1310]),**arrays)
    result={'status':'solver_cause_probe_not_motion_output','question':'Does limited convergence contribute to the jump, and can unpublished LM tuning improve the literal10-solve protocol?',
        'source_report_sha256':sha(run/'report.json'),'code_sha256':sha(__file__),'source_motion_sha256':r['source']['sha256'],'model':c['robot_model'],'model_sha256':sha(ROOT/c['robot_model']),
        'results':results,'limitations':['Each frame uses saved original initial pose; changes do not represent a full sequential motion.','100-solve diagnostic violates paper iteration budget and must never be promoted as a paper output.','Lower objective alone does not prove continuity, correct contact or trainability.']}
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
