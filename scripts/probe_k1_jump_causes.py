"""Frozen-initial-state iteration-budget controls for the two K1 jump intervals.

Diagnostic only: no resulting trajectory replaces a delivered motion.
"""
import copy,hashlib,json,sys
from contextlib import redirect_stdout
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/GMR'))
import mink,numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params


def main():
    out=ROOT/'evaluation/diagnostics/k1_pair_jump_controls_20261217_v1'
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for clip,category,a,b,joint in [('90_19','01_run_up_backflip',287,288,'ALeft_Shoulder_Pitch'),
                                  ('85_14','06_multiple_backflips',1091,1092,'Right_Elbow_Pitch')]:
        parent=ROOT/'projects'/category/'outputs/booster_k1'/('cmu_'+clip)/'run_20261217_k1_pair_baseline_v1'
        report=json.loads((parent/'report.json').read_text('utf-8'))
        with np.load(parent/'trace.npz') as z:trace={k:z[k].copy() for k in z.files}
        with np.load(parent/'raw_before_height.npz') as z:initial=z['initial_qpos_wxyz'].copy();baseline=z['qpos_wxyz'].copy()
        params.IK_CONFIG_DICT['smplx']['booster_k1']=parent/'mapping.json'
        with (out/(clip+'_setup.log')).open('w') as f,redirect_stdout(f):
            solver=GeneralMotionRetargeting('smplx','booster_k1',actual_human_height=report['human_adapter']['height_proxy_m'],verbose=False)
        j=solver.model.joint(joint).qposadr[0]
        hp=trace['human_positions_m'];hq=trace['human_quaternions_wxyz'];hn=trace['human_joint_names'].tolist()
        result={'clip':clip,'joint':joint,'frames':[a,b],'source_sha256':hashlib.sha256((parent/'trace.npz').read_bytes()).hexdigest(),
                'human_target_rotation_changes_deg':{},'trials':[]}
        for name in ['pelvis','left_shoulder','right_shoulder','left_elbow','right_elbow']:
            k=hn.index(name);r=Rotation.from_quat(hq[[a,b],k],scalar_first=True)
            result['human_target_rotation_changes_deg'][name]=float(np.rad2deg((r[1]*r[0].inv()).magnitude()))
        for cap in [10,100]:
            poses=[];stages=[]
            for i in [a,b]:
                solver.configuration.update(initial[i])
                solver.update_targets({n:(hp[i,k].copy(),hq[i,k].copy()) for k,n in enumerate(hn)},offset_to_ground=False)
                for stage,tasks in enumerate([solver.tasks1,solver.tasks2],1):
                    def loss():return float(sum(np.dot(t.cost*t.compute_error(solver.configuration),t.cost*t.compute_error(solver.configuration)) for t in tasks))
                    before=loss();first=before
                    for step in range(cap):
                        v=mink.solve_ik(solver.configuration,tasks,solver.model.opt.timestep,'daqp',.5,limits=solver.ik_limits)
                        solver.configuration.integrate_inplace(v,solver.model.opt.timestep);after=loss()
                        if abs(before-after)<.001:break
                        before=after
                    stages.append({'frame':i,'stage':stage,'solves':step+1,'before':first,'after':after})
                poses.append(solver.configuration.data.qpos.copy())
            if cap==10:assert np.max(abs(np.array(poses)[:,7:]-baseline[[a,b],7:]))<1e-8
            result['trials'].append({'cap':cap,'peak_joint_pair_step_deg':float(abs(np.rad2deg(poses[1][j]-poses[0][j]))),'stages':stages})
        results.append(result)
    (out/'producer.py').write_bytes(Path(__file__).read_bytes())
    (out/'report.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
