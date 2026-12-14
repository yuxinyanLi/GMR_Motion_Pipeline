"""Controlled first-stage task interventions around the 85_14 spike.

Same starting pose, human data, stage2 and solver protocol in every replay.
Diagnostic windows are not standalone motion clips or training candidates.
"""
import copy,csv,hashlib,json,sys
from pathlib import Path
from contextlib import redirect_stdout
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'third_party/GMR'))
import numpy as np,mink
from general_motion_retargeting import GeneralMotionRetargeting,params


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out=ROOT/'evaluation/diagnostics/cmu85_14_stage1_intervention_v1';out.mkdir(parents=True,exist_ok=False)
    run=ROOT/'projects/06_multiple_backflips/outputs/unitree_g1/cmu_85_14/run_20261213_paper_training_damp50_v1'
    report=json.loads((run/'report.json').read_text(encoding='utf-8'));c=report['config']
    params.ROBOT_XML_DICT['unitree_g1']=ROOT/c['robot_model'];params.IK_CONFIG_DICT['smplx']['unitree_g1']=run/'mapping.json'
    with (out/'setup.log').open('w') as f,redirect_stdout(f):
        s=GeneralMotionRetargeting('smplx','unitree_g1',actual_human_height=report['human_adapter']['height_proxy_m'],solver=c['solver'],damping=c['damping'],use_velocity_limit=False,verbose=False)
    with np.load(run/'trace.npz') as z:hp=z['human_positions_m'];hq=z['human_quaternions_wxyz'];hn=z['human_joint_names'].tolist();jn=z['robot_joint_names'].tolist();times=z['timestamps_s']
    with np.load(run/'raw_before_height.npz') as z:initial=z['initial_qpos_wxyz'];expected=z['qpos_wxyz']
    ids=np.arange(1298,1319);dt=float(s.model.opt.timestep);limits=[mink.ConfigurationLimit(s.model)]
    costs=[t.cost.copy() for t in s.tasks1];rows=[];results={};qsets={}
    interventions={'baseline':[],'wrist_orientation_x0p01':['left_wrist'],'elbow_orientation_x0p01':['left_elbow'],'shoulder_orientation_x0p01':['left_shoulder'],'left_arm_orientation_x0p01':['left_shoulder','left_elbow','left_wrist']}
    def loss(tasks):return float(sum(np.dot(t.cost*t.compute_error(s.configuration),t.cost*t.compute_error(s.configuration)) for t in tasks))
    for label,bodies in interventions.items():
        for t,cost in zip(s.tasks1,costs):t.cost[:]=cost
        for body in bodies:s.human_body_to_task1[body].cost[3:]*=.01
        s.configuration.update(initial[ids[0]]);stages=[[],[]];wristerrors=[]
        for frame in ids:
            h={n:(hp[frame,j].copy(),hq[frame,j].copy()) for j,n in enumerate(hn)};s.update_targets(copy.deepcopy(h),offset_to_ground=False)
            for stage,tasks in enumerate([s.tasks1,s.tasks2]):
                before=loss(tasks)
                for iteration in range(c['max_solves_per_stage']):
                    v=mink.solve_ik(s.configuration,tasks,dt,c['solver'],c['damping'],limits=limits);s.configuration.integrate_inplace(v,dt);after=loss(tasks)
                    change=abs(after-before);before=after
                    if change<c['absolute_objective_change_tolerance']:break
                stages[stage].append(s.configuration.data.qpos.copy())
            e=s.human_body_to_task2['left_wrist'].compute_error(s.configuration);wristerrors.append(np.linalg.norm(e[:3]))
        first,final=map(np.array,stages)
        if label=='baseline':assert np.max(np.abs(final-expected[ids]))<1e-8
        step=np.degrees(np.abs(np.diff(final[:,7:],axis=0)));i,j=np.unravel_index(step.argmax(),step.shape);peakpair=np.where(ids==1308)[0][0];pitch=jn.index('left_shoulder_pitch_joint')
        results[label]={'max_joint_step_deg':float(step.max()),'peak_joint':jn[j],'peak_frame_pair':[int(ids[i]),int(ids[i+1])],
            'left_shoulder_pitch_step1308_1309_deg':float(step[peakpair,pitch]),'stage1_pitch_step1308_1309_deg':float(np.degrees(abs(first[peakpair+1,7+pitch]-first[peakpair,7+pitch]))),
            'left_wrist_mean_position_error_m':float(np.mean(wristerrors)),'left_wrist_max_position_error_m':float(np.max(wristerrors)),'diagnostic_only':True}
        qsets[label+'_stage1']=first;qsets[label+'_stage2']=final
        print(label,json.dumps(results[label]),flush=True)
    np.savez_compressed(out/'replays.npz',frame_indices=ids,**qsets)
    result={'status':'controlled_local_replay_not_full_motion_correction','question':'Which first-stage left-arm orientation target contributes to the 21.8s spike?',
        'source_run':str(run.relative_to(ROOT)),'source_report_sha256':sha(run/'report.json'),'input_raw_sha256':sha(run/'raw_before_height.npz'),
        'code_sha256':sha(__file__),'interventions':interventions,'orientation_cost_multiplier':.01,'range_inclusive':[1298,1318],
        'protocol':'Same original initial pose at1298; previous solved frame warm start within each window; baseline must reproduce saved poses; stage2 unchanged',
        'conventions':report['conventions'],'time':{'fps':60,'source_indices':[2596,2636]},'results':results,
        'limitations':['Local intervention can reveal a contributing task but not a unique root cause or full-motion improvement.','Changed tracking objectives may trade accuracy for continuity; no candidate promoted.','No contact, collision, dynamics or training approval.']}
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
