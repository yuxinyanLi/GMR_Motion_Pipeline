"""Linearized nonpenetration/recovery for convex-hull foot vertices and a plane.

Unlike an avoidance-only damper, negative clearance produces a negative bound,
requiring separation. Exact mesh clearance must still be checked after nonlinear
integration. This is geometric IK feasibility, not contact dynamics.
"""
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from mink.limits.limit import Limit,Constraint


class GroundPlaneVertexLimit(Limit):
    def __init__(self,model,foot_geom_ids,plane_geom_id,minimum_clearance=.005):
        self.model=model;self.plane=int(plane_geom_id);self.minimum=float(minimum_clearance)
        if model.geom_type[self.plane]!=mujoco.mjtGeom.mjGEOM_PLANE or model.geom_bodyid[self.plane]!=0:
            raise ValueError('A fixed world plane is required')
        self.feet=[]
        for geom in foot_geom_ids:
            if model.geom_type[geom]!=mujoco.mjtGeom.mjGEOM_MESH:raise ValueError('Expected foot mesh')
            mesh=int(model.geom_dataid[geom]);a=int(model.mesh_vertadr[mesh]);n=int(model.mesh_vertnum[mesh])
            vertices=model.mesh_vert[a:a+n].astype(np.float64)
            hull=ConvexHull(vertices)
            self.feet.append((int(geom),int(model.geom_bodyid[geom]),vertices[hull.vertices]))
        self.num_rows=sum(len(v) for _,_,v in self.feet)

    def compute_qp_inequalities(self,configuration,dt):
        del dt
        data=configuration.data;normal=data.geom_xmat[self.plane].reshape(3,3)[:,2]
        origin=data.geom_xpos[self.plane]
        G=np.empty((self.num_rows,self.model.nv));h=np.empty(self.num_rows)
        jac=np.zeros((3,self.model.nv));row=0
        for geom,body,local in self.feet:
            world=local@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom]
            for point in world:
                mujoco.mj_jac(self.model,data,jac,None,point,body)
                G[row]=-normal@jac
                h[row]=float(normal@(point-origin))-self.minimum
                row+=1
        return Constraint(G=G,h=h)
