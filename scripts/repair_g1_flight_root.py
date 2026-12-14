"""Fixed-posture flight/contact repair with a conditional minimum acceleration.

LP minimizes maximum root-acceleration component; QP then minimizes root change
at that bound. This is not whole-body moment or motor feasibility validation.
"""
import argparse,hashlib,json,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,mujoco,osqp
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation,Slerp
from motion_pipeline.trajectory_rates import generalized_rates
from motion_pipeline.plane_geometry import PlaneGeometry


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--root-offset',type=float,default=.1);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not np.isfinite(args.root_offset) or args.root_offset<=0:raise ValueError('Positive root offset bound required')
    args.output.mkdir(parents=True,exist_ok=False)
    with np.load(args.motion,allow_pickle=False) as z:t={k:z[k].copy() for k in ['qpos_wxyz','timestamps_s','source_frame_indices','joint_names']}
    q=t['qpos_wxyz'];times=t['timestamps_s'];n=len(q);dt=float(np.median(np.diff(times)));assert np.allclose(np.diff(times),dt)
    xml=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml'
    m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m);plane=PlaneGeometry(m);mass=float(m.body_mass.sum());g=-m.opt.gravity[2]
    def force(poses):
        v,a=generalized_rates(poses,dt);result=[];inertia=np.zeros(m.nv)
        for i,pose in enumerate(poses):
            d.qpos[:]=pose;d.qvel[:]=v[i];mujoco.mj_forward(m,d);mujoco.mj_mulM(m,d,inertia,a[i]);result.append((inertia+d.qfrc_bias-d.qfrc_passive)[:3]/mass)
        return np.array(result)
    two=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')/dt**2
    accel=sparse.vstack([two[:1],two,two[-1:]],format='csc');F=sparse.kron(accel,sparse.eye(3),format='csc');f0=force(q)
    perturb=np.zeros((n,3));perturb[n//2,2]=1e-5;probe=q.copy();probe[:,:3]+=perturb
    error=float(np.abs((force(probe)-f0).ravel()-F@perturb.ravel()).max());assert error<1e-7,error
    physical=[j for j in plane.geoms if m.geom_contype[j] or m.geom_conaffinity[j]]
    lo=np.full((n,3),-args.root_offset);hi=np.full((n,3),args.root_offset);heights=[]
    for i,pose in enumerate(q):
        d.qpos[:]=pose;mujoco.mj_forward(m,d);lo[i,2]=max(lo[i,2],.0002-min(plane.lowest(d,j)[0] for j in plane.geoms));heights.append(min(plane.lowest(d,j)[0] for j in physical))
    heights=np.array(heights);flight=heights>.015
    for i,h in enumerate(heights):
        if flight[i]:lo[i,2]=max(lo[i,2],.0155-h)
        else:hi[i,2]=min(hi[i,2],.0145-h)
    rows=[];cols=[];values=[];rhs=[];eqrows=[];eqrhs=[]
    for i in range(n):
        if flight[i]:
            eqrows.extend([3*i+j for j in range(3)]);eqrhs.extend(-f0[i])
        else:
            for direction in [np.array([0,0,-1])]+[np.array([sx,sy,-.6]) for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]]:
                row=len(rhs);nz=np.flatnonzero(direction);rows.extend([row]*len(nz));cols.extend((3*i+nz).tolist());values.extend(direction[nz]);rhs.append(-direction@f0[i])
    T=sparse.csc_matrix((values,(rows,cols)),shape=(len(rhs),3*n));G=[T@F];upper=[np.array(rhs)]
    eq=F[eqrows];eqrhs=np.array(eqrhs)
    rot=Slerp(np.arange(n),Rotation.from_quat(q[:,3:7],scalar_first=True));fr=[];fc=[];fv=[];fh=[]
    for i in range(n-1):
        for f in [.25,.5,.75]:
            pose=(1-f)*q[i]+f*q[i+1];pose[3:7]=rot(i+f).as_quat(scalar_first=True);d.qpos[:]=pose;mujoco.mj_forward(m,d)
            h=min(plane.lowest(d,j)[0] for j in plane.geoms);row=len(fh);fr.extend([row,row]);fc.extend([3*i+2,3*(i+1)+2]);fv.extend([-(1-f),-f]);fh.append(h-.0002)
    G.append(sparse.csc_matrix((fv,(fr,fc)),shape=(len(fh),3*n)));upper.append(np.array(fh))
    velocity=sparse.kron(sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)),sparse.eye(3),format='csc')/dt
    oldv=velocity@q[:,:3].ravel();G.extend([velocity,-velocity]);upper.extend([5-oldv,5+oldv])
    baseG=sparse.vstack(G,format='csc');baseh=np.concatenate(upper);olda=F@q[:,:3].ravel()
    A=sparse.vstack([sparse.hstack([baseG,sparse.csc_matrix((baseG.shape[0],1))]),sparse.hstack([F,-np.ones((3*n,1))]),sparse.hstack([-F,-np.ones((3*n,1))])],format='csc')
    rhs=np.r_[baseh,-olda,olda];E=sparse.hstack([eq,sparse.csc_matrix((len(eqrhs),1))],format='csc')
    objective=np.r_[np.zeros(3*n),1.];answer=linprog(objective,A_ub=A,b_ub=rhs,A_eq=E,b_eq=eqrhs,bounds=list(zip(lo.ravel(),hi.ravel()))+[(0,None)],method='highs')
    report={'status':'conditional_root_plan_infeasible','training_eligible':False,'source':str(args.motion),'source_sha256':sha(args.motion),'code_sha256':sha(__file__),'model_sha256':sha(xml),'rate_module_sha256':sha(ROOT/'motion_pipeline/trajectory_rates.py'),'rate_policy':'adjacent_three_point_acceleration_interval_SO3','lp_status':int(answer.status),'lp_message':answer.message,'frames':n,'fps':1/dt,'force_affine_check_error':error,'flight_frames':np.flatnonzero(flight).tolist(),'parameters':{'root_offset_bound_m':.1,'floor_margin_m':.0002,'planned_flight_min_height_m':.0155,'planned_support_max_height_m':.0145,'velocity_component_m_s':5.,'friction_inner_pyramid':.6,'subdivisions':4},'limitations':['Minimum acceleration is conditional on frozen hinges, root orientations, timing and inferred contact plan','No measured contact labels, full moment/motor feasibility or controlled tracking','Near-ground is not proof of load-bearing; interpolation sampling is not a continuous certificate']}
    if answer.success:
        bound=float(answer.x[-1]);budget=bound*1.001+.001
        C=sparse.vstack([sparse.eye(3*n),baseG,eq,F],format='csc');lower=np.r_[lo.ravel(),np.full(len(baseh),-np.inf),eqrhs,-budget-olda];upper=np.r_[hi.ravel(),baseh,eqrhs,budget-olda]
        P=sparse.eye(3*n,format='csc')+1e-4*velocity.T@velocity
        solver=osqp.OSQP();solver.setup(P=sparse.triu(P,format='csc'),q=np.zeros(3*n),A=C,l=lower,u=upper,verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=30000,polishing=True);qp=solver.solve()
        report.update(minimum_required_root_component_acceleration_m_s2=bound,selected_budget_m_s2=budget,qp_status=qp.info.status)
        if qp.info.status_val in (1,2):
            result=q.copy();result[:,:3]+=qp.x.reshape(n,3);assert np.array_equal(result[:,3:],q[:,3:]);t['qpos_wxyz']=result;np.savez_compressed(args.output/'motion.npz',**t)
            ff=force(result);report.update(status='complete_root_research_candidate_not_training_approval',output_sha256=sha(args.output/'motion.npz'),max_root_offset_m=float(np.abs(qp.x).max()),flight_force_residual_over_bw=float(np.linalg.norm(ff[flight],axis=1).max()/g) if flight.any() else 0.)
    report['parameters']['root_offset_bound_m']=args.root_offset
    for source,name in [(Path(__file__),'producer.py'),(ROOT/'motion_pipeline/trajectory_rates.py','trajectory_rates.py')]:shutil.copyfile(source,args.output/name)
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='flight_frames'},indent=2),flush=True)


if __name__=='__main__':main()
