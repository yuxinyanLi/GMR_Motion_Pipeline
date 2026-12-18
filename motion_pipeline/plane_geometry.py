"""Lowest support point of robot mesh/primitive geometry above a fixed XY plane."""
import mujoco,numpy as np


class PlaneGeometry:
    def __init__(self,model):
        self.model=model;self.vertices={};self.geoms=[]
        for g in range(model.ngeom):
            kind=model.geom_type[g]
            if kind==mujoco.mjtGeom.mjGEOM_PLANE:continue
            if kind==mujoco.mjtGeom.mjGEOM_MESH:
                mesh=model.geom_dataid[g];a=model.mesh_vertadr[mesh];n=model.mesh_vertnum[mesh];self.vertices[g]=model.mesh_vert[a:a+n].astype(float)
            elif not(model.geom_contype[g] or model.geom_conaffinity[g]):continue
            self.geoms.append(g)

    def lowest(self,data,g):
        model=self.model;R=data.geom_xmat[g].reshape(3,3);center=data.geom_xpos[g];kind=model.geom_type[g];size=model.geom_size[g]
        if kind==mujoco.mjtGeom.mjGEOM_MESH:
            vertices=self.vertices[g];j=np.argmin(vertices@R[2]);point=center+R@vertices[j]
        elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:point=center-np.array([0.,0.,size[0]])
        elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:point=center-np.sign(R[2,2])*size[1]*R[:,2]-np.array([0.,0.,size[0]])
        elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:
            axis=R[:,2];direction=np.array([0.,0.,1.])-axis*axis[2];norm=np.linalg.norm(direction)
            radial=direction/norm*size[0] if norm>1e-12 else np.zeros(3)
            point=center-np.sign(axis[2])*size[1]*axis-radial
        elif kind==mujoco.mjtGeom.mjGEOM_BOX:point=center-R@(np.sign(R[2])*size)
        else:raise NotImplementedError(f'Unsupported ground geometry {kind}')
        return float(point[2]),point

    def near_floor_points(self,data,g,band=.01):
        """Retain near-low hull vertices, including tied flat-foot corners.

        Lowest-point-only linearization can miss a different corner after a
        rotation. Exact lowest() remains the nonlinear trial acceptance check.
        """
        from itertools import product
        from scipy.spatial import ConvexHull
        kind=self.model.geom_type[g]
        if kind==mujoco.mjtGeom.mjGEOM_MESH:
            if not hasattr(self,'floor_hulls'):self.floor_hulls={}
            if g not in self.floor_hulls:
                vertices=self.vertices[g]
                self.floor_hulls[g]=vertices[ConvexHull(vertices,qhull_options='QJ').vertices] if len(vertices)>4 else vertices
            local=self.floor_hulls[g]
        elif kind==mujoco.mjtGeom.mjGEOM_BOX:
            local=np.array(list(product([-1.,1.],repeat=3)))*self.model.geom_size[g]
        else:return np.array([self.lowest(data,g)[1]])
        world=local@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        return world[world[:,2]<=world[:,2].min()+band]

    def support_geoms(self,body,kind):
        side='left' if body.startswith('left') else 'right'
        names=[f'{side}_foot{k}_collision' for k in range(1,8)] if kind=='foot' else [f'{side}_hand_collision']
        result=[g for g in self.geoms if self.model.geom(g).name in names]
        if not result:raise ValueError(f'Missing training collision surfaces for {body}')
        return result
