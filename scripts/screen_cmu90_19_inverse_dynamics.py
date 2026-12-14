"""Nominal inverse-dynamics force-fit diagnostic; no controller or policy training.

Fits nearby floor contact forces and bounded motor torques to M*qacc+b-passive.
Allows a normalized residual to expose incompatibility rather than inventing
forces. Nearby surfaces are potential contacts, not measured active contacts.
"""
import argparse,csv,hashlib,json,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np,osqp
from scipy import sparse
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
from motion_pipeline.plane_geometry import PlaneGeometry


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def set_query_margin(model,data,margin):
    """Refresh compiled body bounds after changing collision query margins."""
    model.geom_margin[:]=margin
    mujoco.mj_setConst(model,data)


def bounded_cone_projection(required,force,B,effort,bw,scales,friction):
    """Alternate diagnostic projection with exact nonnegative pyramid generators."""
    columns=[];edges=[];count=len(friction)
    for j,mu in enumerate(friction):
        edge=np.array([[mu,-mu,0.,0.],[0.,0.,mu,-mu],[1.,1.,1.,1.]])
        edges.append(edge);columns.append((force[:,3*j:3*j+3]*bw/scales[:,None])@edge)
    W=np.hstack(columns+[B*effort[None,:]/scales[:,None]])
    lower=np.r_[np.zeros(4*count),-np.ones(len(effort))];upper=np.r_[np.full(4*count,np.inf),np.ones(len(effort))]
    fit=lsq_linear(W,required/scales,bounds=(lower,upper),method='bvls',tol=1e-10,max_iter=1000)
    if not fit.success:raise RuntimeError(('Bounded diagnostic projection failed',fit.message))
    residual=required/scales-W@fit.x;tau=fit.x[4*count:]
    forces=np.stack([edges[j]@fit.x[4*j:4*j+4]*bw for j in range(count)]) if count else np.empty((0,3))
    return residual,tau,forces


def legacy_rates(q,dt):
    r=Rotation.from_quat(q[:,3:7],scalar_first=True);w=(r[2:]*r[:-2].inv()).as_rotvec()/(2*dt);w=np.vstack([w[0],w,w[-1]])
    v=np.c_[np.gradient(q[:,:3],dt,axis=0),r.inv().apply(w),np.gradient(q[:,7:],dt,axis=0)]
    a=np.c_[np.gradient(v[:,:3],dt,axis=0),r.inv().apply(np.gradient(w,dt,axis=0)),np.gradient(v[:,6:],dt,axis=0)]
    return v,a


def rates(q,dt):
    from motion_pipeline.trajectory_rates import generalized_rates
    return generalized_rates(q,dt)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--rate-policy',choices=['legacy','three_point'],default='three_point');p.add_argument('--contact-margin-m',type=float,default=.015,help='Diagnostic candidate-contact proximity, not a reference-motion correction');p.add_argument('--output',type=Path,required=True);args=p.parse_args();assert 0<args.contact_margin_m<=.05;args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,args.output/'producer.py')
    xml=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml';m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m);plane=PlaneGeometry(m)
    # The query margins only identify nearby candidate contacts. They are not a
    # change to the saved robot or a forward simulation of contact forces.
    set_query_margin(m,d,args.contact_margin_m)
    bw=float(m.body_mass.sum()*9.81);effort=np.abs(m.actuator_forcerange[:,1]);B=np.zeros((m.nv,m.nu))
    for k in range(m.nu):B[int(m.jnt_dofadr[m.actuator_trnid[k,0]]),k]=m.actuator_gear[k,0]
    scales=np.r_[np.full(3,bw),np.full(3,bw*.5),effort]
    def fit(q,v,a):
        d.qpos[:]=q;d.qvel[:]=v;mujoco.mj_forward(m,d);mass=np.zeros(m.nv);mujoco.mj_mulM(m,d,mass,a);required=mass+d.qfrc_bias-d.qfrc_passive
        points=[];seen=set()
        for c in d.contact:
            g1,g2=map(int,c.geom)
            if m.geom_type[g1]==mujoco.mjtGeom.mjGEOM_PLANE:g=g2
            elif m.geom_type[g2]==mujoco.mjtGeom.mjGEOM_PLANE:g=g1
            else:continue
            if c.dist>args.contact_margin_m:continue
            point=c.pos.copy();point[2]=float(c.dist);key=(g,*np.round(point,6))
            if key in seen:continue
            seen.add(key);jp=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,None,point,int(m.geom_bodyid[g]))
            points.append((g,point,jp,float(c.friction[0]) if c.dim>=3 else 0.))
        k=len(points);force=np.hstack([x[2].T for x in points]) if k else np.empty((m.nv,0));count=3*k+m.nu+m.nv
        E=np.hstack([force*bw/scales[:,None],B*effort[None,:]/scales[:,None],np.eye(m.nv)])
        low=np.full(count,-np.inf);high=np.full(count,np.inf)
        for j in range(k):low[3*j+2]=0
        low[3*k:3*k+m.nu]=-1;high[3*k:3*k+m.nu]=1
        fr=[]
        for j,(_,_,_,mu) in enumerate(points):
            for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
                row=np.zeros(count);row[3*j:3*j+3]=[sx,sy,-mu];fr.append(row)
        A=sparse.vstack([sparse.csc_matrix(E),sparse.eye(count,format='csc'),sparse.csc_matrix(np.array(fr).reshape(-1,count))],format='csc')
        rhs=required/scales;l=np.r_[rhs,low,np.full(len(fr),-np.inf)];u=np.r_[rhs,high,np.zeros(len(fr))]
        P=sparse.diags(np.r_[np.full(3*k+m.nu,1e-5),np.ones(m.nv)],format='csc');solver=osqp.OSQP();solver.setup(P=P,q=np.zeros(count),A=A,l=l,u=u,verbose=False,eps_abs=1e-6,eps_rel=1e-6,max_iter=10000,polishing=True)
        answer=solver.solve()
        if answer.info.status_val not in (1,2):
            solver.update_settings(max_iter=100000);answer=solver.solve()
        if answer.info.status_val not in (1,2):
            try:residual,tau,f=bounded_cone_projection(required,force,B,effort,bw,scales,[x[3] for x in points]);solver_status='bounded_lsq_fallback'
            except RuntimeError:return {'solver':answer.info.status,'normalized_residual_max':None},None
        else:residual=answer.x[-m.nv:];tau=answer.x[3*k:3*k+m.nu];f=answer.x[:3*k].reshape(k,3)*bw;solver_status=answer.info.status
        result={'solver':solver_status,'candidate_contact_points':k,'candidate_contact_bodies':';'.join(sorted({m.body(int(m.geom_bodyid[g])).name for g,_,_,_ in points})),
            'normalized_residual_max':float(np.abs(residual).max()),'root_force_residual_fraction_bw':float(np.linalg.norm(residual[:3])),
            'root_moment_residual_fraction_bw_halfmeter':float(np.linalg.norm(residual[3:6])),'joint_residual_fraction_effort_max':float(np.abs(residual[6:]).max()),
            'motor_effort_fraction_max':float(np.abs(tau).max()),'total_normal_force_over_bw':float(f[:,2].sum()/bw) if k else 0.,'maximum_point_normal_force_n':float(f[:,2].max()) if k else 0.}
        return result,residual
    home=m.qpos0.copy()
    for j in range(1,m.njnt):
        n=m.joint(j).name;val=-.1 if 'hip_pitch' in n else .3 if 'knee' in n else -.2 if 'ankle_pitch' in n else 1.28 if 'elbow' in n else .2 if 'shoulder_pitch' in n else .2 if n=='left_shoulder_roll_joint' else -.2 if n=='right_shoulder_roll_joint' else 0.;home[m.jnt_qposadr[j]]=val
    d.qpos[:]=home;mujoco.mj_forward(m,d);foot=[g for g in plane.geoms if '_foot' in m.geom(g).name];home[2]-=min(plane.lowest(d,g)[0] for g in foot)-.002
    control,_=fit(home,np.zeros(m.nv),np.zeros(m.nv));assert control['normalized_residual_max'] is not None and control['normalized_residual_max']<1e-3,control
    with np.load(args.motion,allow_pickle=False) as z:q=z['qpos_wxyz'].astype(float);times=z['timestamps_s']
    rate_function=legacy_rates
    if args.rate_policy=='three_point':
        from motion_pipeline.trajectory_rates import generalized_rates
        rate_function=generalized_rates
    v,a=rate_function(q,float(np.median(np.diff(times))));rows=[];residuals=[]
    for i in range(len(q)):
        row,residual=fit(q[i],v[i],a[i]);rows.append(dict(frame=i,time_s=float(times[i]),**row));residuals.append(np.full(m.nv,np.nan) if residual is None else residual)
    keys=sorted({key for row in rows for key in row})
    with (args.output/'frames.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    valid=[r['normalized_residual_max'] for r in rows if r['normalized_residual_max'] is not None];peak=max(rows,key=lambda r:r['normalized_residual_max'] or 0.)
    np.savez_compressed(args.output/'residuals.npz',normalized_generalized_residual=np.stack(residuals))
    report={'status':'nominal_force_fit_diagnostic_not_dynamic_tracking_or_training_approval','code_sha256':sha(args.output/'producer.py'),'model_sha256':sha(xml),'motion_sha256':sha(args.motion),'body_weight_n':bw,'query_margin_m':args.contact_margin_m,
        'friction_model':'Inscribed four-sided friction pyramid; effective generated contact friction and condim; normal forces nonnegative','residual_normalization':'Free force/body weight; free moment/(body weight*0.5m); joint moment/nominal actuator effort',
        'rate_policy':args.rate_policy,'query_margin_constants_refreshed':True,'rate_module_sha256':sha(ROOT/'motion_pipeline/trajectory_rates.py') if args.rate_policy=='three_point' else sha(__file__),
        'static_home_control':control,'frames':len(q),'solved_frames':len(valid),'bounded_lsq_fallback_frames':[r['frame'] for r in rows if r['solver']=='bounded_lsq_fallback'],'unsolved_frames':[{'frame':r['frame'],'time_s':r['time_s'],'solver':r['solver']} for r in rows if r['normalized_residual_max'] is None],'residual_median':float(np.median(valid)),'residual_p95':float(np.percentile(valid,95)),'residual_max':max(valid),'frames_residual_over_0_05':sum(x>.05 for x in valid),'peak':peak,
        'limitations':['Finite-difference acceleration approximation; force fit is a necessary-condition diagnostic, not a policy rollout','Proximity candidates may be above the plane and are not measured active contacts','Friction pyramid is conservative; failures do not prove global physical impossibility','Motor effort bounds do not encode the complete learned action or controller attainable set','No original model change, forward dynamic tracking, reinforcement learning or real robot test']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k in ['static_home_control','residual_median','residual_p95','residual_max','frames_residual_over_0_05','peak']},indent=2))


if __name__=='__main__':main()
