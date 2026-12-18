"""Component-wise K1 force-projection residual with the same quartic objective.

Scalar w*||r||^2 and vector w*||r||*r have identical squared costs and gradients,
but different Gauss-Newton curvature. Actual bounded projections are re-solved
for numerical derivative columns; no frozen-contact Jacobian is substituted.
"""
import numpy as np
from scipy import sparse
from .force_fit_residual import ForceFitResidual


class K1PeakForceFit(ForceFitResidual):
    def transform(self,r):
        return self.weight*max(float(np.linalg.norm(r))-getattr(self,'deadzone',0.),0.)*r
    def value(self,poses,k,frame):
        if frame in getattr(self,'source_flight',set()):
            assert self.model.nu==22 and self.model.nv==28
            assert np.array_equal(self.model.jnt_dofadr[self.model.actuator_trnid[:,0]],np.arange(6,28))
            assert np.allclose(self.model.actuator_gear[:,0],1.)
            r=self.required(poses,k).copy();r[6:]-=np.clip(r[6:],-1.,1.)
            return r
        return self.project(poses,k)[0]

    def evaluate(self,x,jacobian):
        q=np.array([self.coordinates.pose(i,row) for i,row in enumerate(x)])
        n,dim=x.shape;rows=[];cols=[];values=[];residual=[];peak=0.;root_peak=0.;norm_peak=0.;eps=2e-5
        raw=[];pr=[];pc=[];pv=[]
        for index,i in enumerate(self.frames):
            lo=min(max(i-1,0),n-3);k=i-lo;poses=q[lo:lo+3].copy();r=self.value(poses,k,i);norm=float(np.linalg.norm(r))
            raw.append(r.copy())
            residual.append(self.transform(r));peak=max(peak,float(abs(r).max()));root_peak=max(root_peak,float(np.linalg.norm(r[:3])));norm_peak=max(norm_peak,norm)
            if not jacobian or (norm<getattr(self,'deadzone',0.)-1e-6 and not getattr(self,'linearize_all_forces',False)):continue
            for local in range(3):
                frame=lo+local
                for c in range(dim):
                    xp=x[frame].copy();xm=xp.copy();xp[c]+=eps;xm[c]-=eps
                    plus=poses.copy();minus=poses.copy();plus[local]=self.coordinates.pose(frame,xp);minus[local]=self.coordinates.pose(frame,xm)
                    rp=self.value(plus,k,i);rm=self.value(minus,k,i)
                    physical=(rp-rm)/(2*eps);pnz=np.flatnonzero(abs(physical)>1e-10)
                    pr.extend((index*self.model.nv+pnz).tolist());pc.extend([frame*dim+c]*len(pnz));pv.extend(physical[pnz].tolist())
                    derivative=(self.transform(rp)-self.transform(rm))/(2*eps)
                    nz=np.flatnonzero(abs(derivative)>1e-10)
                    rows.extend((index*self.model.nv+nz).tolist());cols.extend([frame*dim+c]*len(nz));values.extend(derivative[nz].tolist())
        J=sparse.csc_matrix((values,(rows,cols)),shape=(len(self.frames)*self.model.nv,x.size)) if jacobian else None
        if jacobian:self.physical_linearization=(np.array(raw),sparse.csc_matrix((pv,(pr,pc)),shape=J.shape))
        return np.concatenate(residual),J,dict(frames=self.frames,maximum_residual_component=peak,
            maximum_root_force_residual_over_bw=root_peak,unweighted_norm_max=norm_peak,
            weighted_residual_norm=float(np.linalg.norm(residual)),deadzone=getattr(self,'deadzone',0.),
            representation='vector w*max(norm(r)-deadzone,0)*r; default zero deadzone preserves quartic cost')
