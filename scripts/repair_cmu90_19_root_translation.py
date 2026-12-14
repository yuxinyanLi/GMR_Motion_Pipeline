"""90_19 controlled experiment: fixed articulation/orientation, root XYZ only.

World net force is affine in root translation when all orientations and hinges
are fixed. Enforce a frozen no-near-contact flight plan and sampled floor bounds.
This cannot certify moments, motor torque or controlled dynamic tracking.
"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np,osqp
from scipy import sparse
from scipy.spatial.transform import Rotation,Slerp
from motion_pipeline.centroidal_force import generalized_rates
from motion_pipeline.plane_geometry import PlaneGeometry


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--root-acceleration',type=float,default=30.);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not np.isfinite(args.root_acceleration) or args.root_acceleration<=0:raise ValueError('Positive finite research acceleration budget required')
    args.output.mkdir(parents=True,exist_ok=False)
    xml=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml'
    anchor=ROOT/'evaluation/diagnostics/cmu90_19_temporal_collision_v2/contact_audit/anchors.json'
    with np.load(args.motion,allow_pickle=False) as z:t={k:z[k].copy() for k in ['qpos_wxyz','timestamps_s','source_frame_indices','joint_names']}
    q=t['qpos_wxyz'];times=t['timestamps_s'];n=len(q);dt=float(np.median(np.diff(times)));assert n==433 and abs(dt-.02)<1e-9
    m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m);plane=PlaneGeometry(m);mass=float(m.body_mass.sum());gravity=float(-m.opt.gravity[2])
    def forces(poses):
        v,a=generalized_rates(poses,dt);result=[];inertia=np.zeros(m.nv)
        for i,pose in enumerate(poses):
            d.qpos[:]=pose;d.qvel[:]=v[i];mujoco.mj_forward(m,d);mujoco.mj_mulM(m,d,inertia,a[i]);result.append((inertia+d.qfrc_bias-d.qfrc_passive)[:3]/mass)
        return np.array(result)
    D=sparse.lil_matrix((n,n));D[0,0]=-1/dt;D[0,1]=1/dt;D[-1,-2]=-1/dt;D[-1,-1]=1/dt
    for i in range(1,n-1):D[i,i-1]=-.5/dt;D[i,i+1]=.5/dt
    two=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')/dt**2
    F=sparse.kron(sparse.vstack([two[:1],two,two[-1:]],format='csc'),sparse.eye(3),format='csc');f0=forces(q)
    eps=1e-5;perturb=np.zeros(n*3);perturb[300*3+2]=eps
    changed=q.copy();changed[:,:3]+=perturb.reshape(n,3)
    linear_error=float(np.abs((forces(changed)-f0).ravel()-F@perturb).max());assert linear_error<1e-7,linear_error
    lo=np.full(n*3,-.1);hi=np.full(n*3,.1);physical=[g for g in plane.geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
    near_heights=[];support=json.loads(anchor.read_text())['anchors']
    for i,pose in enumerate(q):
        d.qpos[:]=pose;mujoco.mj_forward(m,d);lo[3*i+2]=max(lo[3*i+2],.001-min(plane.lowest(d,g)[0] for g in plane.geoms))
        near_heights.append(min(plane.lowest(d,g)[0] for g in physical))
        for a in support:
            if a['start_output_frame']/60-1e-8<=times[i]<=a['end_output_frame']/60+1e-8:
                height=min(plane.lowest(d,g)[0] for g in plane.support_geoms(a['body'],a['kind']))
                hi[3*i+2]=min(hi[3*i+2],.0081-height)
    # No duration filter or dropped boundary: every seed frame without a native
    # physical surface within the diagnostic 15mm margin is assigned free flight.
    flight=np.array(near_heights)>.015
    for i,height in enumerate(near_heights):
        if flight[i]:lo[3*i+2]=max(lo[3*i+2],.016-height)
        else:hi[3*i+2]=min(hi[3*i+2],.014-height)
    rows=[];cols=[];vals=[];low=[];high=[]
    for i in range(n):
        directions=[np.eye(3)[j] for j in range(3)] if flight[i] else [np.array([0,0,1])]+[np.array([sx,sy,-.6]) for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]]
        for j,v in enumerate(directions):
            row=len(low);nz=np.where(v)[0];rows.extend([row]*len(nz));cols.extend((3*i+nz).tolist());vals.extend(v[nz]);c=float(v@f0[i])
            low.append(-c if flight[i] or j==0 else -np.inf);high.append(-c if flight[i] else np.inf if j==0 else -c)
    T=sparse.csc_matrix((vals,(rows,cols)),shape=(len(low),n*3))
    A=[sparse.eye(n*3,format='csc'),T@F];lower=[lo,np.array(low)];upper=[hi,np.array(high)]
    rotation=Slerp(np.arange(n),Rotation.from_quat(q[:,3:7],scalar_first=True));fr=[];fc=[];fv=[];fb=[]
    for i in range(n-1):
        for fraction in [.25,.5,.75]:
            pose=(1-fraction)*q[i]+fraction*q[i+1];pose[3:7]=rotation(i+fraction).as_quat(scalar_first=True)
            d.qpos[:]=pose;mujoco.mj_forward(m,d);height=min(plane.lowest(d,g)[0] for g in plane.geoms)
            row=len(fb);fr.extend([row,row]);fc.extend([3*i+2,3*(i+1)+2]);fv.extend([1-fraction,fraction]);fb.append(.001-height)
    A.append(sparse.csc_matrix((fv,(fr,fc)),shape=(len(fb),n*3)));lower.append(np.array(fb));upper.append(np.full(len(fb),np.inf))
    d1=sparse.kron(sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)),sparse.eye(3),format='csc')/dt
    d2=sparse.kron(sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n)),sparse.eye(3),format='csc')/dt**2
    for op,budget in [(d1,5.),(d2,args.root_acceleration)]:
        old=op@q[:,:3].ravel();A.append(op*dt**(1 if op is d1 else 2));scale=dt**(1 if op is d1 else 2);lower.append((-budget-old)*scale);upper.append((budget-old)*scale)
    # A soft force target reduces inertial demand; it is not a motor limit.
    target=np.tile([0.,0.,gravity],(n,1));target[flight]=0.;weights=np.where((times>=5.82)&(times<=6.20),10.,.1);W=sparse.diags(np.repeat(weights/gravity**2,3),format='csc')
    P=100*sparse.eye(n*3,format='csc')+F.T@W@F+.002*d1.T@d1
    gradient=F.T@(W@(f0-target).ravel())+.002*d1.T@(d1@q[:,:3].ravel())
    solver=osqp.OSQP();solver.setup(P=sparse.triu(P,format='csc'),q=np.asarray(gradient),A=sparse.vstack(A,format='csc'),l=np.concatenate(lower),u=np.concatenate(upper),verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=50000,polishing=True)
    answer=solver.solve();report={'status':'root_translation_optimization_failed','training_eligible':False,'source':str(args.motion),'source_sha256':sha(args.motion),'model_sha256':sha(xml),'anchor_sha256':sha(anchor),'code_sha256':sha(__file__),'solver':answer.info.status,'iterations':int(answer.info.iter),'primal_residual':float(answer.info.prim_res),'dual_residual':float(answer.info.dual_res),'force_affine_check_max_error_m_s2':linear_error,'flight_frames':np.where(flight)[0].tolist(),'flight_policy':'Frozen seed native physical minimum >15mm at every frame; no omitted boundary frames','parameters':{'root_offset_m':.1,'floor_margin_m':.001,'support_max_height_m':.0081,'root_component_velocity_m_s':5.,'root_component_acceleration_m_s2':30.,'friction_inner_pyramid':.6,'force_target':'Soft BW force target; weight10 in5.82..6.20s,0.1elsewhere','subframes':4},'limitations':['Only root XYZ changes; infeasibility does not prove other postures or contact plans impossible','No contact moments, motor limits or dynamic tracking proof','No source overwrite or timing change']}
    if answer.info.status_val in (1,2):
        result=q.copy();result[:,:3]+=answer.x.reshape(n,3)
        assert np.array_equal(result[:,3:],q[:,3:]);t['qpos_wxyz']=result
        np.savez_compressed(args.output/'motion.npz',**t);ff=forces(result)
        report.update(status='root_translation_research_candidate_not_training_approval',output_sha256=sha(args.output/'motion.npz'),max_root_offset_m=float(np.abs(answer.x).max()),minimum_normal_force_over_bw=float(ff[:,2].min()/gravity),flight_force_residual_max_over_bw=float(np.linalg.norm(ff[flight],axis=1).max()/gravity))
    parent=ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2';pr=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    human=ROOT/'evaluation/diagnostics/cmu90_19_human_50fps_v1/human_trace_50fps.npz';clock=ROOT/'evaluation/reports/cmu90_19_clock_verified_v1.json'
    report['parameters']['contact_plan_consistency']='Every seed flight frame remains >=16mm; every seed support candidate remains <=14mm native physical minimum'
    report['parameters']['root_component_acceleration_m_s2']=args.root_acceleration
    report.update(question='Can fixed articulation preserve hand capacity while exact root-XYZ force constraints and a consistent contact plan repair trajectory dynamics?',optimizer_sha256=sha(__file__),parent_run=str(parent.relative_to(ROOT)),parent_report_sha256=sha(parent/'report.json'),parent_trace_sha256=sha(parent/'trace.npz'),human_trace=str(human.relative_to(ROOT)),human_trace_sha256=sha(human),clock_report=str(clock.relative_to(ROOT)),clock_report_sha256=sha(clock),
        robot_model=str(xml.relative_to(ROOT)),input_hashes={str(k.relative_to(ROOT)):sha(k) for k in [xml,parent/'mapping.json',parent/'trace.npz',parent/'report.json',human,anchor,args.motion.resolve()]},
        source_hashes=pr.get('parent_input_hashes',pr['input_hashes']),gmr_commit=pr['gmr_commit'],time=dict(pr['time'],target_fps=50,output_frames=n,last_source_index=float(t['source_frame_indices'][-1]),timestamp_span_s=float(times[-1]),stride=2.4,timing_status='native_clock_verified_120fps'),conventions=pr['conventions'],
        seed_path=str(args.motion),seed_sha256=sha(args.motion),settings=report['parameters'],root_policy='Only absolute root XYZ changes within +/-10cm; every hinge and root quaternion remains bitwise equal to seed',self_collision_policy='Relative body geometry is invariant under global root translation; independently re-audit physical and hand proxies',contact_targets={'path':str(anchor.relative_to(ROOT)),'sha256':sha(anchor),'cost':None,'status':'Frozen inferred support-height bounds, not measured forces'},
        method='Convex root-XYZ QP with fixed articulation and exact affine world net-force derivative',centroidal_force={'flight_policy':report['flight_policy'],'scope':'Exact root-XYZ net-force conditions only; no moment or actuator feasibility proof'},subframe_geometry={'subdivisions':4,'intervals':'all','floor_margin_m':.001})
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k not in ['input_hashes','source_hashes','conventions']},indent=2),flush=True)


if __name__=='__main__':main()
