"""Sparse two-frame geometry rows for a specified reference interpolation.

Root orientation is fixed quaternion SLERP. Selected scalar coordinates use
linear interpolation, so their point-Jacobian blocks distribute exactly to the
two endpoints. Sampling is not a continuous-time collision certificate.
"""
import mujoco,numpy as np
from scipy import sparse
from .mesh_separation import MeshSeparation
from .plane_geometry import PlaneGeometry


class SubframeGeometry:
    def __init__(self,model,coordinates,subdivisions=4,intervals=None):
        self.model=model;self.data=mujoco.MjData(model);self.coordinates=coordinates
        self.separation=MeshSeparation(model);self.samples=[];self.geoms=[]
        self.plane=PlaneGeometry(model)
        for i in range(len(coordinates.base)-1):
            if intervals is not None and i not in intervals:continue
            for k in range(1,subdivisions):
                self.samples.append((i,k/subdivisions))

    def evaluate(self,x,jacobian):
        n,dimension=x.shape;rows=[];cols=[];values=[];bounds=[]
        min_floor=np.inf;min_self=np.inf;floor_violation=0.;self_violation=0.
        jp=np.zeros((3,self.model.nv))
        def add(i,A,B,gradient,bound):
            row=len(bounds)
            for endpoint,T in [(i,A),(i+1,B)]:
                g=gradient@T;nz=np.where(np.abs(g)>1e-12)[0]
                rows.extend([row]*len(nz));cols.extend((endpoint*dimension+nz).tolist());values.extend(g[nz].tolist())
            bounds.append(bound)
        for i,fraction in self.samples:
            pose,A,B=self.coordinates.interpolate(i,fraction,x,jacobian)
            self.data.qpos[:]=pose;mujoco.mj_forward(self.model,self.data);data=self.data
            for g in self.plane.geoms:
                height,point=self.plane.lowest(data,g)
                min_floor=min(min_floor,height);floor_violation+=max(.002-height,0.)**2
                if jacobian and height<.08:
                    mujoco.mj_jac(self.model,data,jp,None,point,int(self.model.geom_bodyid[g]))
                    add(i,A,B,-jp[2],height-.002)
            gradients,h,minimum,violation,_=self.separation.query(data,np.arange(self.model.nv),jacobian)
            min_self=min(min_self,minimum);self_violation+=violation
            if jacobian:
                for gradient,bound in zip(gradients,h):add(i,A,B,gradient,bound)
        G=sparse.csc_matrix((values,(rows,cols)),shape=(len(bounds),n*dimension))
        return G,np.array(bounds),{'min_variable_mesh_clearance_m':min_floor,'geometry_violation_squared':floor_violation,
            'minimum_self_distance_m':min_self,'collision_violation_squared':self_violation}
