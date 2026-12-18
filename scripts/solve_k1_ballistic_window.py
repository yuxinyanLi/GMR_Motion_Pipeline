"""Affine whole-body root-force repair inside a preserved complete K1 clip.

With rotations and joint trajectories fixed, required world root force changes
by total_mass * root_translation_acceleration. This identity is numerically
checked before imposing source-conditioned unforced-flight constraints.
"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np,osqp
from scipy import sparse
from scipy.spatial.transform import Rotation,Slerp
from motion_pipeline.force_fit_residual import ForceFitResidual
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.temporal_ik import derivative_operators


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--start',type=int,required=True);p.add_argument('--end',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'producer.py').write_bytes(Path(__file__).read_bytes())
    with np.load(a.seed) as z:q=z['qpos_wxyz'].astype(float);times=z['timestamps_s'];source=z['source_frame_indices'];names=z['joint_names']
    plan=json.loads(a.plan.read_text('utf-8'));assert np.array_equal(source,plan['source_frame_indices'])
    rawpath=ROOT/plan['source'];assert hashlib.sha256(rawpath.read_bytes()).hexdigest()==plan['source_sha256']
    with np.load(rawpath,allow_pickle=False) as z:raw=z['markers']
    markers=np.stack([np.stack([np.interp(source,np.arange(len(raw)),raw[:,j,k]) for k in range(3)],axis=1) for j in range(raw.shape[1])],axis=1)
    supported=np.zeros(len(q),dtype=bool)
    for ids in plan['support_frames'].values():supported[ids]=True
    candidate=(markers[:,:,2].min(axis=1)>.1)&~supported;air=np.zeros(len(q),dtype=bool);ids=np.flatnonzero(candidate)
    for g in np.split(ids,np.where(np.diff(ids)>1)[0]+1):
        if len(g)>=5:air[g]=True
    start,end=a.start,a.end;n=end-start+1;assert 1<=start<end<len(q)-1
    m=mujoco.MjModel.from_xml_path(str(ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml'));d=mujoco.MjData(m);plane=PlaneGeometry(m)
    fm=mujoco.MjModel.from_xml_path(str(ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml'));fitter=ForceFitResidual(fm,None,.02,[],weight=1.,margin=.015)
    original=[];projected=[]
    for i in range(start+1,end):
        original.append(fitter.required(q[i-1:i+2],1)[:3]);projected.append(fitter.project(q[i-1:i+2],1)[0][:3])
    original=np.array(original);projected=np.array(projected)
    # Check the translational Newton identity for every scalar axis.
    checked=int(next(i for i in range(start+2,end-1) if air[i]));error=0.;eps=1e-6
    for endpoint,coefficient in enumerate([1.,-2.,1.]):
        for axis in range(3):
            plus=q[checked-1:checked+2].copy();minus=plus.copy();plus[endpoint,axis]+=eps;minus[endpoint,axis]-=eps
            derivative=(fitter.required(plus,1)[:3]-fitter.required(minus,1)[:3])/(2*eps)
            expected=np.eye(3)[axis]*coefficient/(9.81*.02**2);error=max(error,float(abs(derivative-expected).max()))
    assert error<1e-4,('Newton translation identity',error)
    D1,D2=derivative_operators(n,3,.02);F=D2/9.81;size=n*3;I=sparse.eye(size,format='csc')
    P=.1*I+F.T@F+.0001*(D1.T@D1);linear=F.T@projected.ravel()
    lo=np.full(size,-.15);hi=np.full(size,.15);lo[:6]=hi[:6]=0.;lo[-6:]=hi[-6:]=0.
    rows=[];cols=[];values=[];glo=[];ghi=[];rot=Rotation.from_quat(q[start:end+1,3:7],scalar_first=True)
    ts=np.arange((n-1)*4+1)/200;rotations=Slerp(np.arange(n)/50,rot)(ts).as_quat(scalar_first=True)
    for k,t in enumerate(ts):
        i=min(k//4,n-2);fraction=(k-i*4)/4;pose=(1-fraction)*q[start+i]+fraction*q[start+i+1];pose[3:7]=rotations[k]
        d.qpos[:]=pose;mujoco.mj_forward(m,d);minimum=min(plane.lowest(d,g)[0] for g in plane.geoms)
        margin=0. if (i<1 or i>=n-3) else .0005
        row=len(glo);rows.extend([row,row]);cols.extend([i*3+2,(i+1)*3+2]);values.extend([1-fraction,fraction]);glo.append(margin-minimum);ghi.append(np.inf)
    G=sparse.csc_matrix((values,(rows,cols)),shape=(len(glo),size))
    flight_local=np.array([i-start-1 for i in range(start+1,end) if air[i]],dtype=int)
    flight_rows=np.array([[3*i+j for j in range(3)] for i in flight_local]).ravel()
    E=D2[flight_rows]*.02**2;equal=-original[flight_local].ravel()*9.81*.02**2
    A=sparse.vstack([I,G,E],format='csc');lower=np.r_[lo,glo,equal];upper=np.r_[hi,ghi,equal]
    solver=osqp.OSQP();solver.setup(P=sparse.triu(P*.001,format='csc'),q=np.asarray(linear)*.001,A=A,l=lower,u=upper,
        eps_abs=1e-8,eps_rel=1e-8,max_iter=200000,polishing=True,verbose=False)
    answer=solver.solve();report=dict(qp_status=answer.info.status,newton_identity_max_error=error,
        motion_id=plan['motion_id'],window=[start,end],flight_global_frames=(flight_local+start+1).tolist(),
        seed_sha256=hashlib.sha256(a.seed.read_bytes()).hexdigest(),source_plan_sha256=hashlib.sha256(a.plan.read_bytes()).hexdigest(),
        flight_policy='Untrimmed >=5-sample all-marker min Z>10cm and no source-support hypothesis; diagnostic assumption',training_eligible=False)
    if answer.info.status_val in [1,2]:
        result=q.copy();result[start:end+1,:3]+=answer.x.reshape(n,3)
        result[start:start+2]=q[start:start+2];result[end-1:end+1]=q[end-1:end+1]
        actual=[]
        for i in flight_local+start+1:actual.append(fitter.required(result[i-1:i+2],1)[:3])
        error=float(abs(np.array(actual)).max());report['unforced_root_translation_residual_peak']=error;report['max_translation_change_m']=float(abs(result[:,:3]-q[:,:3]).max())
        assert error<1e-3,('Flight equality check',error)
        assert np.array_equal(result[:start+2],q[:start+2]) and np.array_equal(result[end-1:],q[end-1:])
        assert np.array_equal(result[:,3:],q[:,3:])
        np.savez_compressed(a.output/'motion.npz',qpos_wxyz=result,timestamps_s=times,source_frame_indices=source,joint_names=names)
    (a.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))


if __name__=='__main__':main()
