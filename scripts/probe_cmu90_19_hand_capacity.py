"""Optimistic upper bound on arm-supported vertical force at fixed 90_19 poses.

Uses an OUTER square friction cone and ignores torso/leg constraints. If its
finite force maximum is still too small, exact tracking at that fixed pose and
derivatives is incompatible with the stated nominal arm motor limits. It does
not prove the motion cannot be adapted or learned with tracking deviations.
"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from scipy.optimize import linprog
from motion_pipeline.centroidal_force import generalized_rates


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    xml=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml';m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m);m.geom_margin[:]=.015
    with np.load(args.motion,allow_pickle=False) as z:q=z['qpos_wxyz'].astype(float);times=z['timestamps_s']
    v,a=generalized_rates(q,float(np.median(np.diff(times))));bw=float(m.body_mass.sum()*9.81);rows=[]
    for i in [293,300,307,310]:
        d.qpos[:]=q[i];d.qvel[:]=v[i];mujoco.mj_forward(m,d);mass=np.zeros(m.nv);mujoco.mj_mulM(m,d,mass,a[i]);req=mass+d.qfrc_bias-d.qfrc_passive;points=[];all_bodies=set()
        for c in d.contact:
            g1,g2=map(int,c.geom)
            if m.geom_type[g1]==mujoco.mjtGeom.mjGEOM_PLANE:g=g2
            elif m.geom_type[g2]==mujoco.mjtGeom.mjGEOM_PLANE:g=g1
            else:continue
            if c.dist>.015:continue
            body=m.body(int(m.geom_bodyid[g])).name;all_bodies.add(body);point=c.pos.copy();point[2]=float(c.dist)
            jp=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,None,point,int(m.geom_bodyid[g]));points.append((body,jp,float(c.friction[0]) if c.dim>=3 else 0.))
        hands={};total=0.;finite=True
        for side in ['left','right']:
            contacts=[(jp,mu) for body,jp,mu in points if body.startswith(side+'_') and any(term in body for term in ['wrist','elbow','shoulder'])]
            ids=[int(m.jnt_dofadr[m.joint(j).id]) for j in [side+'_'+tail+'_joint' for tail in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']]]
            caps=np.array([25.,25.,25.,25.,25.,5.,5.]);k=len(contacts)
            if not k:hands[side]={'maximum_vertical_force_n':0.,'contact_points':0};continue
            J=np.hstack([jp[:,ids].T for jp,mu in contacts]);A=[J,-J];b=[caps+req[ids],caps-req[ids]]
            friction=[]
            for j,(_,mu) in enumerate(contacts):
                for axis,sign in [(0,1),(0,-1),(1,1),(1,-1)]:
                    row=np.zeros(3*k);row[3*j+axis]=sign;row[3*j+2]=-mu;friction.append(row)
            A.append(np.array(friction));b.append(np.zeros(len(friction)));objective=np.zeros(3*k);objective[2::3]=-1
            answer=linprog(objective,A_ub=np.vstack(A),b_ub=np.concatenate(b),bounds=[bound for _ in contacts for bound in [(None,None),(None,None),(0,None)]],method='highs')
            maximum=float(-answer.fun) if answer.success else None
            axis=d.xmat[m.body(side+'_wrist_yaw_link').id].reshape(3,3)[:,0]
            hands[side]={'lp_status':int(answer.status),'message':answer.message,'maximum_vertical_force_n':maximum,'contact_points':k,'hand_axis_to_down_deg':float(np.degrees(np.arccos(np.clip(-axis[2],-1,1))))}
            if maximum is None:finite=False
            else:total+=maximum
        only_arms=all(any(term in body for term in ['wrist','elbow','shoulder']) for body in all_bodies)
        rows.append({'frame':i,'time_s':float(times[i]),'required_total_vertical_force_n':float(req[2]),'required_total_vertical_force_over_bw':float(req[2]/bw),
            'nearby_contact_bodies':sorted(all_bodies),'only_arm_contacts':only_arms,'arm_results':hands,'finite_optimistic_total_capacity_n':total if finite else None,
            'required_force_exceeds_optimistic_arm_bound':bool(only_arms and finite and req[2]>total+1e-3)})
    report={'status':'fixed_pose_arm_capacity_counterfactual','code_sha256':sha(__file__),'motion_sha256':sha(args.motion),'model_sha256':sha(xml),'friction':'Outer square, optimistic relative to the circular Coulomb cone','rows':rows,
        'limitations':['Fixed pose, finite-difference velocity/acceleration; no proof against other poses or timing','Ignores torso/leg constraints, making capacity an optimistic upper bound','Nominal motor limits from the pinned training model, not a hardware load-rating test','No training or original input modifications']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
