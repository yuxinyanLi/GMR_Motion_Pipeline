"""Conservative static contact-point candidates from source marker observations.

Near-ground + slow + sustained + spatially compact observations. These are
kinematic anchors, not measured contact forces or automatically approved labels.
"""
import mujoco
import numpy as np


def infer_static_anchors(model,source_markers,labels,seed_qpos,scale,dt=1/60,height=.08,speed=.25,min_frames=5,max_radius=.03,surface_band=.001):
    candidates=[];data=mujoco.MjData(model)
    for side,prefix in [('left','L'),('right','R')]:
        for kind,terms in [('foot',['HEE','TOE','MT5']),('hand',['FIN','IWR','OWR'])]:
            body=side+('_ankle_roll_link' if kind=='foot' else '_rubber_hand')
            geoms=[g for g in range(model.ngeom) if model.geom_bodyid[g]==model.body(body).id and model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
            if not geoms:raise ValueError('Missing contact surface')
            g=geoms[0];mesh=model.geom_dataid[g];a=model.mesh_vertadr[mesh];n=model.mesh_vertnum[mesh];local_vertices=model.mesh_vert[a:a+n].astype(float)
            marker_candidates=[]
            for term in terms:
                name=prefix+term;j=labels.index(name);points=source_markers[:,j];velocity=np.gradient(points,dt,axis=0)
                flag=(points[:,2]<height)&(np.linalg.norm(velocity[:,:2],axis=1)<speed)
                idx=np.where(flag)[0]
                for segment in np.split(idx,np.where(np.diff(idx)>1)[0]+1):
                    if len(segment)<min_frames:continue
                    center=np.median(points[segment],axis=0)
                    radius=float(np.linalg.norm(points[segment,:2]-center[:2],axis=1).max())
                    if radius>max_radius:continue
                    marker_candidates.append((len(segment),segment,name,center,radius))
            # Keep a single material point per body and frame; avoid contradictory
            # heel/toe locks during rolling. Prefer longer reliable observations.
            used=set()
            for _,segment,name,center,radius in sorted(marker_candidates,key=lambda v:-v[0]):
                available=np.array([i for i in segment if int(i) not in used],dtype=int)
                for part in np.split(available,np.where(np.diff(available)>1)[0]+1):
                    if len(part)<min_frames:continue
                    marker_index=labels.index(name)
                    center=np.median(source_markers[part,marker_index],axis=0)
                    radius=float(np.linalg.norm(source_markers[part,marker_index,:2]-center[:2],axis=1).max())
                    start=int(part[0]);end=int(part[-1]);data.qpos[:]=seed_qpos[start];mujoco.mj_forward(model,data)
                    world=local_vertices@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
                    target=np.r_[center[:2]*scale,.002]
                    # Choose a surface point near the sole/palm low surface at the
                    # initial anchor pose, closest to the scaled source footprint.
                    eligible=np.where(world[:,2]<=world[:,2].min()+surface_band)[0]
                    point=world[eligible[np.linalg.norm(world[eligible,:2]-target[:2],axis=1).argmin()]]
                    local=data.xmat[model.body(body).id].reshape(3,3).T@(point-data.xpos[model.body(body).id])
                    candidates.append({'body':body,'kind':kind,'source_marker':name,'start_output_frame':start,'end_output_frame':end,
                        'body_local_point':local.tolist(),'world_target':target.tolist(),'source_xy_radius_m':radius,
                        'position_cost':80.,'status':'inferred_static_contact_candidate'})
                    used.update(map(int,part))
    return candidates
