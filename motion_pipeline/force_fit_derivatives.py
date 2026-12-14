"""Faster envelope derivatives using MuJoCo inverse-dynamics state Jacobians.

The projection/value is identical to ForceFitResidual. Contact constraints are
disabled only in a private derivative model, to differentiate M*a+b-passive.
Frozen contact force geometry is differentiated separately by kinematic FK.
"""
import copy
import mujoco
import numpy as np
from scipy import sparse
from .force_fit_residual import ForceFitResidual
from .trajectory_rates import generalized_rates


class FastForceFitResidual(ForceFitResidual):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.derivative_model=copy.copy(self.model)
        self.derivative_model.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        self.derivative_data=mujoco.MjData(self.derivative_model)

    def external_scalar(self,pose,points,forces,normal):
        m=self.model;d=self.data;d.qpos[:]=pose
        mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
        value=0.
        for (body,local,_),force in zip(points,forces):
            point=d.xpos[body]+d.xmat[body].reshape(3,3)@local
            jp=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,None,point,body)
            value+=float(normal@((jp.T@force)/self.scales))
        return value

    def evaluate(self,x,jacobian):
        if not jacobian:return super().evaluate(x,False)
        q=np.stack([self.coordinates.pose(i,row) for i,row in enumerate(x)])
        n,dim=x.shape;residual=[];rows=[];cols=[];values=[];eps=2e-6;component_peak=0.
        fm=self.derivative_model;fd=self.derivative_data
        for row,i in enumerate(self.frames):
            lo=min(max(i-1,0),n-3);k=i-lo;poses=q[lo:lo+3].copy()
            r,points,forces=self.project(poses,k);norm=float(np.linalg.norm(r));residual.append(self.weight*norm)
            component_peak=max(component_peak,float(np.abs(r).max()))
            if norm<1e-7:continue
            normal=r/norm;v,a=generalized_rates(poses,self.dt)
            fd.qpos[:]=poses[k];fd.qvel[:]=v[k];fd.qacc[:]=a[k]
            mujoco.mj_inverse(fm,fd)
            required=self.required(poses,k)*self.scales
            if np.max(np.abs(fd.qfrc_inverse-required))>1e-6:raise AssertionError('Unconstrained inverse-dynamics derivative model differs from force target')
            fq=np.zeros((fm.nv,fm.nv));fv=fq.copy();fa=fq.copy()
            mujoco.mjd_inverseFD(fm,fd,1e-6,False,fq,fv,fa,None,None,None,None)
            gq=fq@(normal/self.scales);gv=fv@(normal/self.scales);ga=fa@(normal/self.scales)
            for local in range(3):
                frame=lo+local;S=self.coordinates.velocity_map(frame,x[frame])
                for c in range(dim):
                    plus=poses.copy();minus=poses.copy();xp=x[frame].copy();xm=xp.copy();xp[c]+=eps;xm[c]-=eps
                    plus[local]=self.coordinates.pose(frame,xp);minus[local]=self.coordinates.pose(frame,xm)
                    vp,ap=generalized_rates(plus,self.dt);vm,am=generalized_rates(minus,self.dt)
                    grad=float(gv@((vp[k]-vm[k])/(2*eps))+ga@((ap[k]-am[k])/(2*eps)))
                    if local==k:
                        grad+=float(gq@S[:,c])
                        if points:grad-=(self.external_scalar(plus[k],points,forces,normal)-self.external_scalar(minus[k],points,forces,normal))/(2*eps)
                    grad*=self.weight
                    if abs(grad)>1e-10:rows.append(row);cols.append(frame*dim+c);values.append(grad)
        return np.array(residual),sparse.csc_matrix((values,(rows,cols)),shape=(len(residual),x.size)),{'frames':self.frames,'weighted_residual_norm':float(np.linalg.norm(residual)),'unweighted_norm_max':float(max(residual,default=0)/self.weight),'maximum_residual_component':component_peak}
