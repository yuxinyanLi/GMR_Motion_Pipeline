"""Necessary generalized effort at joints unreachable by the selected contacts.

This is a soft adaptation objective, not a dynamics certificate. Caller supplies
seed foot-only frames and must recheck contact candidates after optimization.
"""
import copy
import mujoco
import numpy as np
from scipy import sparse
from .trajectory_rates import generalized_rates


class RequiredJointEffort:
    def __init__(self, model, coordinates, dt, frames, joint_names, weight=120., target_fraction=.9):
        self.model=copy.copy(model)
        self.model.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        self.data=mujoco.MjData(self.model)
        self.coordinates=coordinates;self.dt=dt;self.frames=sorted(set(frames))
        self.weight=weight;self.target_fraction=target_fraction
        self.dofs=[];self.limits=[]
        for name in joint_names:
            joint=model.joint(name).id;self.dofs.append(int(model.jnt_dofadr[joint]))
            actuator=next(i for i in range(model.nu) if model.actuator_trnid[i,0]==joint)
            self.limits.append(float(max(abs(model.actuator_forcerange[actuator]))*abs(model.actuator_gear[actuator,0])))
        self.dofs=np.asarray(self.dofs);self.limits=np.asarray(self.limits)

    def evaluate(self,x,jacobian):
        q=np.stack([self.coordinates.pose(i,row) for i,row in enumerate(x)])
        n,dim=x.shape;rows=[];cols=[];values=[];residual=[];peak=0.;eps=2e-6
        m=self.model;d=self.data
        for frame in self.frames:
            lo=min(max(frame-1,0),n-3);k=frame-lo;poses=q[lo:lo+3].copy()
            v,a=generalized_rates(poses,self.dt)
            d.qpos[:]=poses[k];d.qvel[:]=v[k];d.qacc[:]=a[k];mujoco.mj_inverse(m,d)
            normalized=d.qfrc_inverse[self.dofs]/self.limits
            peak=max(peak,float(np.abs(normalized).max()))
            active=np.where(abs(normalized)>self.target_fraction)[0]
            start=len(residual)
            residual.extend(self.weight*np.sign(normalized)*np.maximum(abs(normalized)-self.target_fraction,0.))
            if not jacobian or not len(active):continue
            fq=np.zeros((m.nv,m.nv));fv=fq.copy();fa=fq.copy()
            mujoco.mjd_inverseFD(m,d,1e-6,False,fq,fv,fa,None,None,None,None)
            for local in range(3):
                i=lo+local;S=self.coordinates.velocity_map(i,x[i]) if local==k else None
                for c in range(dim):
                    xp=x[i].copy();xm=x[i].copy();xp[c]+=eps;xm[c]-=eps
                    plus=poses.copy();minus=poses.copy()
                    plus[local]=self.coordinates.pose(i,xp);minus[local]=self.coordinates.pose(i,xm)
                    vp,ap=generalized_rates(plus,self.dt);vm,am=generalized_rates(minus,self.dt)
                    gradient=((vp[k]-vm[k])/(2*eps))@fv+((ap[k]-am[k])/(2*eps))@fa
                    if local==k:gradient+=S[:,c]@fq
                    gradients=self.weight*gradient[self.dofs]/self.limits
                    for j in active:
                        if abs(gradients[j])>1e-10:rows.append(start+j);cols.append(i*dim+c);values.append(gradients[j])
        J=sparse.csc_matrix((values,(rows,cols)),shape=(len(residual),x.size)) if jacobian else None
        return np.asarray(residual),J,{'necessary_effort_fraction_max':peak,'selected_frames':len(self.frames)}
