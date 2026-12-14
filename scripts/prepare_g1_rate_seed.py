"""Convex temporal feasibility seed, not a retargeted or accepted final motion.

Keep root poses and source sampling; solve all hinge angles jointly under the
recorded nominal soft ranges, coupled ankle limits and real-time budgets.
Full nonlinear target/geometry optimization must follow this initialization.
"""
import argparse,hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
import mujoco,numpy as np,osqp
from scipy import sparse


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    with np.load(args.motion,allow_pickle=False) as z:t={k:z[k].copy() for k in z.files if k in ['qpos_wxyz','timestamps_s','source_frame_indices','joint_names']}
    q=t['qpos_wxyz'];n=len(q);m=mujoco.MjModel.from_xml_path(str(args.model));names=[m.joint(i).name for i in range(1,m.njnt)]
    if 'joint_names' in t:assert names==t['joint_names'].tolist()
    dt=float(np.median(np.diff(t['timestamps_s'])));assert np.allclose(np.diff(t['timestamps_s']),dt,rtol=0,atol=1e-10)
    dim=len(names);I=sparse.eye(n*dim,format='csc')
    d1=sparse.kron(sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n)),sparse.eye(dim),format='csc')
    d2=sparse.kron(sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n)),sparse.eye(dim),format='csc')
    bounds=m.jnt_range[1:];center=bounds.mean(axis=1);half=.9*np.diff(bounds,axis=1).ravel()/2
    A=[I,d1,d2];lo=[np.tile(center-half,n),np.full((n-1)*dim,-9*dt),np.full((n-2)*dim,-150*dt**2)];hi=[np.tile(center+half,n),-lo[1],-lo[2]]
    C=[];ranges=[]
    for k,node in enumerate(ET.parse(args.model).getroot().findall('./tendon/fixed')):
        row=np.zeros(dim)
        for j in node.findall('joint'):row[names.index(j.get('joint'))]=float(j.get('coef'))
        C.append(row);ranges.append(m.tendon_range[k])
    if C:
        A.append(sparse.kron(sparse.eye(n),sparse.csc_matrix(C),format='csc'));lo.append(np.tile(np.array(ranges)[:,0],n));hi.append(np.tile(np.array(ranges)[:,1],n))
    solver=osqp.OSQP();solver.setup(P=I,q=-q[:,7:].ravel(),A=sparse.vstack(A,format='csc'),l=np.concatenate(lo),u=np.concatenate(hi),verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=50000,polishing=True)
    answer=solver.solve();assert answer.info.status_val in (1,2),answer.info.status
    result=q.copy();result[:,7:]=answer.x.reshape(n,dim)
    v=float(np.abs(np.diff(result[:,7:],axis=0)).max()/dt);a=float(np.abs(np.diff(result[:,7:],n=2,axis=0)).max()/dt**2)
    assert v<=9.001 and a<=150.01,(v,a)
    t['qpos_wxyz']=result;t['joint_names']=np.array(names);np.savez_compressed(args.output/'motion.npz',**t)
    report={'status':'rate_feasible_initialization_requires_nonlinear_geometry_repair','training_eligible':False,'source_sha256':sha(args.motion),'source':str(args.motion),'model_sha256':sha(args.model),'code_sha256':sha(Path(__file__)),'output_sha256':sha(args.output/'motion.npz'),'solver':answer.info.status,'frames':n,'fps':1/dt,'max_joint_speed_rad_s':v,'max_joint_acceleration_rad_s2':a,'max_hinge_change_rad':float(np.abs(result[:,7:]-q[:,7:]).max()),'soft_limit_factor':.9,'coupled_tendon_count':len(C),'limitations':['Root poses unchanged','No human target or collision claim; use only as a new nonlinear-IK initialization','No crop, timing change or source overwrite']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
