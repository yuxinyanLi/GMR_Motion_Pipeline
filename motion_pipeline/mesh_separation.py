"""Signed convex-mesh distance and analytic point-Jacobian separation rows.

Reference geometry only; original model collision masks are not changed. Rubber
hand visuals are included so their disabled contact masks cannot hide overlap.
"""
import itertools
import mujoco
import numpy as np


class MeshSeparation:
    def __init__(self,model,margin=.001,detection=.08,use_aabb=True):
        self.model=model;self.margin=margin;self.detection=detection
        geoms=[];seen=set()
        for g in range(model.ngeom):
            body=model.body(int(model.geom_bodyid[g])).name
            physical=bool(model.geom_contype[g] or model.geom_conaffinity[g])
            hand=body in ('left_rubber_hand','right_rubber_hand')
            if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE or not (physical or hand):continue
            key=(int(model.geom_bodyid[g]),int(model.geom_dataid[g]),tuple(model.geom_pos[g]),tuple(model.geom_quat[g]))
            if key in seen:continue
            seen.add(key);geoms.append(g)
        pairs=[]
        excluded=set(map(int,model.exclude_signature))
        for a,b in itertools.combinations(geoms,2):
            ba,bb=sorted(map(int,model.geom_bodyid[[a,b]]))
            if (ba<<16)+bb in excluded:continue
            wa,wb=map(int,model.body_weldid[model.geom_bodyid[[a,b]]])
            if wa==wb:continue
            pa=int(model.body_weldid[model.body_parentid[wa]]);pb=int(model.body_weldid[model.body_parentid[wb]])
            if wa==pb or wb==pa:continue
            pairs.append((a,b))
        self.pairs=np.array(pairs,dtype=int).reshape(-1,2)
        self.radii=model.geom_rbound[self.pairs].sum(axis=1)
        self.use_aabb=use_aabb and hasattr(model,'geom_aabb')
        if self.use_aabb:
            self.box_geoms=np.unique(self.pairs)
            inverse=np.full(model.ngeom,-1,dtype=int);inverse[self.box_geoms]=np.arange(len(self.box_geoms))
            self.box_pairs=inverse[self.pairs]
            self.box_centers=model.geom_aabb[self.box_geoms,:3].copy()
            self.box_extents=model.geom_aabb[self.box_geoms,3:].copy()+1e-6

    def query(self,data,selected_v,jacobian):
        pairs=self.pairs
        delta=data.geom_xpos[pairs[:,1]]-data.geom_xpos[pairs[:,0]]
        keep=np.linalg.norm(delta,axis=1)<=self.radii+self.detection
        if self.use_aabb:
            rotation=data.geom_xmat[self.box_geoms].reshape(-1,3,3)
            centers=data.geom_xpos[self.box_geoms]+np.einsum('gij,gj->gi',rotation,self.box_centers)
            extents=np.einsum('gij,gj->gi',abs(rotation),self.box_extents)
            lower,upper=centers-extents,centers+extents;a,b=self.box_pairs.T
            gaps=np.maximum(0.,np.maximum(lower[a]-upper[b],lower[b]-upper[a]))
            keep&=np.linalg.norm(gaps,axis=1)<=self.detection+1e-9
        rows=[];bounds=[];minimum=np.inf;violation=0.;nearest=None
        segment=np.zeros(6);ja=np.zeros((3,self.model.nv));jb=ja.copy()
        for a,b in pairs[keep]:
            distance=float(mujoco.mj_geomDistance(self.model,data,int(a),int(b),self.detection,segment))
            if distance>=self.detection-1e-10:continue
            if distance<minimum:minimum=distance;nearest=[int(a),int(b)]
            violation+=max(self.margin-distance,0.)**2
            if not jacobian:continue
            if abs(distance)<1e-12:continue
            # For penetration, signed distance reverses the segment direction.
            normal=(segment[3:]-segment[:3])/distance
            mujoco.mj_jac(self.model,data,ja,None,segment[:3],int(self.model.geom_bodyid[a]))
            mujoco.mj_jac(self.model,data,jb,None,segment[3:],int(self.model.geom_bodyid[b]))
            grad=(normal@(jb-ja))[selected_v]
            if np.linalg.norm(grad)<1e-10:continue
            rows.append(-grad)
            bound=distance-self.margin
            bounds.append(bound if bound>=0 else .5*bound)
        return np.array(rows).reshape(-1,len(selected_v)),np.array(bounds),minimum,violation,nearest
