"""Nominal bounded inverse-dynamics residual for explicitly reviewed intervals.

The projection fits candidate floor forces and motor torques. Its envelope
derivative differentiates dynamics and frozen material contact points; candidate
selection and the active-set/friction coefficients are fixed during each local
linearization. Values and contact candidates are recomputed for every trial.
This is an offline reference adaptation objective, not dynamic tracking.
"""
import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import lsq_linear
from .trajectory_rates import generalized_rates


class ForceFitResidual:
    def __init__(self,model,coordinates,dt,frames,weight=20.,margin=.015):
        self.model=model;self.coordinates=coordinates;self.dt=dt
        self.frames=sorted(set(frames));self.weight=weight;self.margin=margin
        self.data=mujoco.MjData(model);model.geom_margin[:]=margin
        self.diagnostics={'projection_calls':0,'extended_qp_retries':0,'bounded_lsq_fallbacks':0}
        mujoco.mj_setConst(model,self.data)
        self.bw=float(model.body_mass.sum()*-model.opt.gravity[2])
        self.effort=np.abs(model.actuator_forcerange[:,1])
        self.scales=np.r_[np.full(3,self.bw),np.full(3,self.bw*.5),self.effort]
        self.B=np.zeros((model.nv,model.nu))
        for j in range(model.nu):
            self.B[int(model.jnt_dofadr[model.actuator_trnid[j,0]]),j]=model.actuator_gear[j,0]

    def required(self,poses,k,points=None,forces=None):
        v,a=generalized_rates(poses,self.dt);d=self.data;m=self.model
        d.qpos[:]=poses[k];d.qvel[:]=v[k];mujoco.mj_forward(m,d)
        inertial=np.zeros(m.nv);mujoco.mj_mulM(m,d,inertial,a[k])
        result=inertial+d.qfrc_bias-d.qfrc_passive
        if points is not None:
            for (body,local,mu),force in zip(points,forces):
                world=d.xpos[body]+d.xmat[body].reshape(3,3)@local
                jp=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,None,world,body)
                result-=jp.T@force
        return result/self.scales

    def project(self,poses,k):
        self.diagnostics['projection_calls']+=1
        m=self.model;d=self.data;required=self.required(poses,k)
        points=[];matrices=[];seen=set()
        for c in d.contact:
            g1,g2=map(int,c.geom)
            if m.geom_type[g1]==mujoco.mjtGeom.mjGEOM_PLANE:g=g2
            elif m.geom_type[g2]==mujoco.mjtGeom.mjGEOM_PLANE:g=g1
            else:continue
            if c.dist>self.margin:continue
            point=c.pos.copy();point[2]=float(c.dist)
            key=(g,*np.round(point,6))
            if key in seen:continue
            seen.add(key);body=int(m.geom_bodyid[g])
            local=d.xmat[body].reshape(3,3).T@(point-d.xpos[body])
            jp=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,None,point,body)
            points.append((body,local,float(c.friction[0]) if c.dim>=3 else 0.))
            matrices.append(jp.T*self.bw/self.scales[:,None])
        nc=len(points);nw=3*nc+m.nu;total=nw+m.nv
        E=np.hstack(matrices+[self.B*self.effort[None,:]/self.scales[:,None],np.eye(m.nv)])
        lo=np.full(total,-np.inf);hi=np.full(total,np.inf)
        for j in range(nc):lo[j*3+2]=0.
        lo[3*nc:nw]=-1.;hi[3*nc:nw]=1.
        friction=[]
        for j,(_,_,mu) in enumerate(points):
            for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]:
                row=np.zeros(total);row[j*3:j*3+3]=[sx,sy,-mu];friction.append(row)
        A=sparse.vstack([sparse.csc_matrix(E),sparse.eye(total),sparse.csc_matrix(np.array(friction).reshape(-1,total))],format='csc')
        tolerance=getattr(self,'projection_tolerance',1e-6)
        assert 0<tolerance<=1e-4
        primal_tolerance=min(1e-4,100*tolerance)
        solver=osqp.OSQP();solver.setup(P=sparse.diags(np.r_[np.full(nw,1e-8),np.ones(m.nv)],format='csc'),q=np.zeros(total),A=A,l=np.r_[required,lo,np.full(len(friction),-np.inf)],u=np.r_[required,hi,np.zeros(len(friction))],verbose=False,eps_abs=tolerance,eps_rel=tolerance,max_iter=10000,polishing=True)
        solution=solver.solve()
        if solution.info.status_val not in (1,2) or solution.info.prim_res>primal_tolerance:
            self.diagnostics['extended_qp_retries']+=1;solver.update_settings(max_iter=100000)
            solution=solver.solve()
        if solution.info.status_val not in (1,2) or solution.info.prim_res>primal_tolerance:
            # The projection is always feasible because the residual is free.
            # Use a different bounded least-squares formulation when ADMM stalls.
            # Four nonnegative cone-edge coefficients generate exactly the same
            # L1 friction pyramid; bounded motor variables retain their limits.
            self.diagnostics['bounded_lsq_fallbacks']+=1;edges=[];columns=[]
            for j,(_,_,mu) in enumerate(points):
                edge=np.array([[mu,-mu,0.,0.],[0.,0.,mu,-mu],[1.,1.,1.,1.]])
                edges.append(edge);columns.append(matrices[j]@edge)
            W=np.hstack(columns+[self.B*self.effort[None,:]/self.scales[:,None]])
            low=np.r_[np.zeros(4*nc),-np.ones(m.nu)];high=np.r_[np.full(4*nc,np.inf),np.ones(m.nu)]
            if W.shape[1]:
                fit=lsq_linear(W,required,bounds=(low,high),method='bvls',tol=1e-10,max_iter=1000)
                if not fit.success:raise RuntimeError(('Bounded force projection failed',fit.message))
                residual=required-W@fit.x
                forces=np.stack([edges[j]@fit.x[4*j:4*j+4]*self.bw for j in range(nc)]) if nc else np.empty((0,3))
            else:residual=required;forces=np.empty((0,3))
            return residual,points,forces
        return solution.x[-m.nv:],points,solution.x[:3*nc].reshape(nc,3)*self.bw

    def evaluate(self,x,jacobian):
        q=np.stack([self.coordinates.pose(i,row) for i,row in enumerate(x)])
        n,dim=x.shape;residual=[];rows=[];cols=[];values=[];eps=2e-6;component_peak=0.
        for row,i in enumerate(self.frames):
            lo=min(max(i-1,0),n-3);k=i-lo;poses=q[lo:lo+3].copy()
            r,points,forces=self.project(poses,k);norm=float(np.linalg.norm(r))
            component_peak=max(component_peak,float(np.abs(r).max()))
            residual.append(self.weight*norm)
            if not jacobian or norm<1e-7:continue
            normal=r/norm
            for local in range(3):
                frame=lo+local
                for c in range(dim):
                    plus=poses.copy();minus=poses.copy();xp=x[frame].copy();xm=xp.copy();xp[c]+=eps;xm[c]-=eps
                    plus[local]=self.coordinates.pose(frame,xp);minus[local]=self.coordinates.pose(frame,xm)
                    grad=self.weight*normal@((self.required(plus,k,points,forces)-self.required(minus,k,points,forces))/(2*eps))
                    if abs(grad)>1e-10:rows.append(row);cols.append(frame*dim+c);values.append(float(grad))
        return np.array(residual),sparse.csc_matrix((values,(rows,cols)),shape=(len(residual),x.size)),{'frames':self.frames,'weighted_residual_norm':float(np.linalg.norm(residual)),'unweighted_norm_max':float(max(residual,default=0)/self.weight),'maximum_residual_component':component_peak}
