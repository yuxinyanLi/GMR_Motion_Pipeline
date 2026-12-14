"""Necessary net-force conditions for a fixed nominal contact/flight hypothesis.

Actual force is measured from M*qacc+b-passive. Its scalar-trajectory Jacobian
uses differentiated COM position; it is exact for free XYZ translations and an
approximation for articulated/rotating coordinates. Nonlinear values are always
recomputed. This does not constrain moments or prove actuator feasibility.
"""
import mujoco,numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from .plane_geometry import PlaneGeometry
from .trajectory_rates import generalized_rates as three_point_rates


def generalized_rates(q,dt):
    return three_point_rates(q,dt)


class CentroidalForce:
    def __init__(self,model,coordinates,dt):
        self.model=model;self.coordinates=coordinates;self.dt=dt;self.data=mujoco.MjData(model);self.mass=float(model.body_mass.sum());self.gravity=float(-model.opt.gravity[2]);self.pelvis=model.body('pelvis').id
        n=len(coordinates.base);D=sparse.lil_matrix((n,n))
        D[0,0]=-1/dt;D[0,1]=1/dt;D[-1,-2]=-1/dt;D[-1,-1]=1/dt
        for i in range(1,n-1):D[i,i-1]=-.5/dt;D[i,i+1]=.5/dt
        two=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')/dt**2
        self.acceleration=sparse.kron(sparse.vstack([two[:1],two,two[-1:]],format='csc'),sparse.eye(3),format='csc')
        plane=PlaneGeometry(model);heights=[];friction=[]
        physical=[g for g in plane.geoms if model.geom_contype[g] or model.geom_conaffinity[g]]
        for pose in coordinates.base:
            self.data.qpos[:]=pose;mujoco.mj_forward(model,self.data);values=[(plane.lowest(self.data,g)[0],g) for g in physical];heights.append(min(h for h,g in values))
            near=[g for h,g in values if h<=.025];friction.append(max((.6 if '_foot' in model.geom(g).name else 1. for g in near),default=.6))
        raw=np.where(np.array(heights)>.025)[0];self.flight=np.zeros(n,dtype=bool)
        for group in np.split(raw,np.where(np.diff(raw)>1)[0]+1):
            if len(group)>=5:self.flight[group[1:-1]]=True
        self.friction=np.array(friction)

    def evaluate(self,x,jacobian):
        q=np.stack([self.coordinates.pose(i,row) for i,row in enumerate(x)]);v,a=generalized_rates(q,self.dt);forces=[];blocks=[];mass=np.zeros(self.model.nv)
        for i in range(len(q)):
            self.data.qpos[:]=q[i];self.data.qvel[:]=v[i];mujoco.mj_forward(self.model,self.data);mujoco.mj_mulM(self.model,self.data,mass,a[i])
            forces.append((mass+self.data.qfrc_bias-self.data.qfrc_passive)[:3]/self.mass)
            if jacobian:
                jp=np.zeros((3,self.model.nv));mujoco.mj_jacSubtreeCom(self.model,self.data,jp,self.pelvis);blocks.append(sparse.csc_matrix(jp@self.coordinates.velocity_map(i,x[i])))
        forces=np.array(forces);row=[];col=[];values=[];measured=[]
        for i,force in enumerate(forces):
            directions=[np.eye(3)[j]*sign for j in range(3) for sign in [1,-1]] if self.flight[i] else [np.array([0.,0.,-1.])]+[np.array([sx,sy,-self.friction[i]]) for sx,sy in [(1,1),(1,-1),(-1,1),(-1,-1)]]
            for direction in directions:
                r=len(measured);nz=np.where(direction!=0)[0];row.extend([r]*len(nz));col.extend((3*i+nz).tolist());values.extend(direction[nz]);measured.append(float(direction@force))
        T=sparse.csc_matrix((values,(row,col)),shape=(len(measured),3*len(q)));measured=np.array(measured);bad=np.maximum(measured,0.)
        h=-measured*self.dt**2;h[h<0]*=.5
        J=self.acceleration@sparse.block_diag(blocks,format='csc') if jacobian else sparse.csc_matrix((3*len(q),x.size))
        G=T@J*self.dt**2
        meta={'centroidal_force_violation_squared':float(bad@bad*self.dt**4),'centroidal_force_violation_l1_scaled':float(bad.sum()*self.dt**2),'centroidal_force_constraint_violation_max':float(bad.max()),
            'minimum_normal_force_over_bw':float(forces[:,2].min()/self.gravity),'flight_force_residual_max_over_bw':float(np.linalg.norm(forces[self.flight],axis=1).max()/self.gravity) if self.flight.any() else 0.}
        return G,h,meta
