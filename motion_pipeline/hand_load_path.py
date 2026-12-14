"""Clip-specific arm load-path targets, not an inverse-dynamics guarantee.

For the diagnosed hand-only support interval, prefer joint origins near the
contact-to-shoulder line. Weights scale with the seed reaction demand and motor
effort; source targets remain present. The direction and ramp are frozen and
recorded, so an optimizer cannot remove the task by lifting a hand.
"""
import mujoco,numpy as np
from .plane_geometry import PlaneGeometry
from .centroidal_force import generalized_rates


class HandLoadPath:
    def __init__(self,model,coordinates,times,strength=2.,window=(5.82,6.20),ramp=8):
        self.model=model;self.data=mujoco.MjData(model);self.plane=PlaneGeometry(model);self.coordinates=coordinates;self.tasks=[[] for _ in times]
        q=coordinates.base;v,a=generalized_rates(q,float(np.median(np.diff(times))));mass=np.zeros(model.nv);bw=float(model.body_mass.sum()*9.81)
        foot=[g for g in self.plane.geoms if '_foot' in model.geom(g).name and (model.geom_contype[g] or model.geom_conaffinity[g])]
        sides={side:[] for side in ['left','right']};forces=[]
        for i,pose in enumerate(q):
            self.data.qpos[:]=pose;self.data.qvel[:]=v[i];mujoco.mj_forward(model,self.data);mujoco.mj_mulM(model,self.data,mass,a[i]);forces.append((mass+self.data.qfrc_bias-self.data.qfrc_passive)[:3].copy())
            if not(window[0]<=times[i]<=window[1]) or min(self.plane.lowest(self.data,g)[0] for g in foot)<=.025:continue
            for side in sides:
                g=model.geom(side+'_hand_collision').id;height,point=self.plane.lowest(self.data,g)
                if height>.015:continue
                shoulder=model.body(side+'_shoulder_pitch_link').id;axis=self.data.xpos[shoulder]-point;axis/=np.linalg.norm(axis)
                sides[side].append((i,g,axis.copy()))
        forces=np.array(forces);record={}
        for side,active in sides.items():
            if not active:continue
            peak=max(float(np.linalg.norm(forces[i]))/2 for i,g,axis in active);demand=max(bw/2,peak)
            indices=np.array([i for i,g,axis in active]);axes=np.stack([axis for i,g,axis in active]);g=active[0][1]
            bodies=[model.body(side+'_'+name+'_link').id for name in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']]
            caps=[25.,25.,25.,25.,25.,5.,5.]
            for i in range(len(q)):
                k=int(np.abs(indices-i).argmin());distance=abs(int(indices[k])-i);weight=max(0.,1-distance/(ramp+1))
                if weight<=0:continue
                axis=axes[k];P=np.eye(3)-np.outer(axis,axis)
                self.tasks[i].append((g,P,bodies,strength*weight*demand/np.array(caps)))
            record[side]={'seed_hand_only_frames':indices.tolist(),'reaction_design_force_per_arm_n':demand,'axis':'Frozen seed contact-to-shoulder-pitch direction','ramp_frames':ramp,'strength':strength}
        self.record={'window_s':list(window),'sides':record,'scope':'Lever-arm heuristic using nominal motor efforts; must recheck actual force capacity and full dynamics'}

    def evaluate(self,data,frame,S,jacobian):
        residual=[];blocks=[]
        for geom,P,bodies,weights in self.tasks[frame]:
            _,point=self.plane.lowest(data,geom);jp=np.zeros((3,self.model.nv))
            if jacobian:
                # The capsule support position is end-cap center minus world Z
                # radius. Its geometric derivative uses the end-cap center;
                # material-point velocity is a separate diagnostic.
                center=point+np.array([0.,0.,self.model.geom_size[geom,0]])
                mujoco.mj_jac(self.model,data,jp,None,center,int(self.model.geom_bodyid[geom]))
            for body,weight in zip(bodies,weights):
                residual.append(weight*(P@(data.xpos[body]-point)))
                if jacobian:
                    jb=np.zeros((3,self.model.nv));mujoco.mj_jacBody(self.model,data,jb,None,body);blocks.append(weight*(P@(jb-jp)@S))
        return residual,blocks
