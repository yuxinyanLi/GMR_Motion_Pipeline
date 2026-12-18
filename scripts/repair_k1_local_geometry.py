"""K1 arm-only nonlinear geometry controls and full-clip repair seeds.

SLSQP closest-pose projection with exact nonlinear geometry constraints. A seed
is not a smooth trajectory or a training admission. Original files stay intact.
"""
import argparse, hashlib, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
import osqp
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation, Slerp
from motion_pipeline.mesh_separation import MeshSeparation
from motion_pipeline.plane_geometry import PlaneGeometry


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--full',action='store_true')
    p.add_argument('--subframes',type=int,default=1);p.add_argument('--sweeps',type=int,default=1);p.add_argument('--clip',choices=['90_19','85_14'])
    p.add_argument('--all-joints',action='store_true');p.add_argument('--seed-dir',type=Path)
    p.add_argument('--smooth',action='store_true',help='Alternate closest-pose time-budget and nonlinear geometry projections')
    p.add_argument('--velocity',type=float,default=8.);p.add_argument('--acceleration',type=float,default=200.)
    p.add_argument('--root-z',action='store_true');p.add_argument('--contacts-dir',type=Path);p.add_argument('--support-height',type=float,default=.008);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'producer.py').write_bytes(Path(__file__).read_bytes())
    index=json.loads((ROOT/'data/indexes/retargeting/run_20261217_k1_pair_geometry_review_v1/manifest.json').read_text('utf-8'))
    results=[]
    for item in index['references']:
        if a.clip and item['motion_id']!='cmu:'+a.clip:continue
        ref=ROOT/item['reference'];assert hashlib.sha256(ref.read_bytes()).hexdigest()==item['sha256']
        parent=ref.parent.parent
        with np.load(parent/'robot_motion.npz') as z:q=z['qpos_wxyz'].astype(float);times=z['timestamps_s'];source=z['source_frame_indices'];names=z['joint_names']
        if a.seed_dir:
            with np.load(a.seed_dir/item['motion_id'].replace(':','_')/'motion.npz') as z:
                assert np.array_equal(z['timestamps_s'],times)
                q=z['qpos_wxyz'].astype(float).copy()
        m=mujoco.MjModel.from_xml_path(str(ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml'));data=mujoco.MjData(m)
        sel=np.arange(22) if a.all_joints else np.arange(2,10);qadr=sel+7;vadr=sel+6;plane=PlaneGeometry(m);sep=MeshSeparation(m)
        if a.root_z:qadr=np.r_[2,qadr];vadr=np.r_[2,vadr]
        arm_bodies=[]
        for body in range(1,m.nbody):
            if m.body_parentid[body] in arm_bodies or any(j in sel+1 for j in range(m.body_jntadr[body],m.body_jntadr[body]+m.body_jntnum[body])):arm_bodies.append(body)
        pairs=[tuple(map(int,pair)) for pair in sep.pairs if any(m.geom_bodyid[g] in arm_bodies for g in pair)]
        geoms=[g for g in plane.geoms if m.geom_bodyid[g] in arm_bodies]
        if a.root_z:geoms=plane.geoms
        contacts=None;support_masks={};support_geoms={}
        if a.contacts_dir:
            contacts=json.loads((a.contacts_dir/(item['motion_id'].replace(':','_')+'.json')).read_text('utf-8'))
            assert np.array_equal(contacts['source_frame_indices'],source)
            assert hashlib.sha256((ROOT/contacts['source']).read_bytes()).hexdigest()==contacts['source_sha256']
            for body,frames in contacts['support_frames'].items():
                mask=np.zeros(len(q),dtype=bool);mask[frames]=True;support_masks[body]=mask
                support_geoms[body]=[g for g in plane.geoms if m.geom_bodyid[g]==m.body(body).id and (m.geom_contype[g] or m.geom_conaffinity[g])]
        coordinate_lo=np.tile(m.jnt_range[sel+1,0],(len(q),1));coordinate_hi=np.tile(m.jnt_range[sel+1,1],(len(q),1))
        if a.root_z:coordinate_lo=np.c_[q[:,2]-.15,coordinate_lo];coordinate_hi=np.c_[q[:,2]+.15,coordinate_hi]
        weights_cost=np.r_[100.,np.ones(len(sel))] if a.root_z else np.ones(len(sel))
        qp=q.copy();records=[];margin=.0005
        dense_times=np.arange((len(q)-1)*a.subframes+1)/(50*a.subframes)
        rotations=Slerp(times,Rotation.from_quat(q[:,3:7],scalar_first=True))(dense_times).as_quat(scalar_first=True)
        samples=list(range(len(dense_times))) if a.full else [228*a.subframes if item['motion_id']=='cmu:90_19' else round(17.97*50*a.subframes)]
        cycles=[]
        for sweep in range(a.sweeps):
          if a.smooth:
            from motion_pipeline.temporal_ik import derivative_operators
            D1,D2=derivative_operators(len(qp),len(qadr),.02);size=len(qp)*len(qadr);I=sparse.eye(size,format='csc')
            lo=coordinate_lo.ravel();hi=coordinate_hi.ravel()
            vb=np.tile(np.r_[3.,np.full(len(sel),a.velocity)] if a.root_z else np.full(len(sel),a.velocity),len(qp)-1)
            ab=np.tile(np.r_[30.,np.full(len(sel),a.acceleration)] if a.root_z else np.full(len(sel),a.acceleration),len(qp)-2)
            A=sparse.vstack([I,D1*.02,D2*.02**2],format='csc')
            solver=osqp.OSQP();solver.setup(P=I,q=-qp[:,qadr].ravel(),A=A,
                l=np.r_[lo,-vb*.02,-ab*.02**2],u=np.r_[hi,vb*.02,ab*.02**2],
                verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=50000,polishing=True)
            answer=solver.solve();assert answer.info.status_val in [1,2],answer.info.status
            qp[:,qadr]=answer.x.reshape(len(qp),len(qadr))
          repaired_this_sweep=0
          for sample in samples:
            frame=min(sample//a.subframes,len(q)-2);fraction=(sample-frame*a.subframes)/a.subframes
            weights=np.array([1-fraction,fraction]);pose=weights[0]*qp[frame]+weights[1]*qp[frame+1];pose[3:7]=rotations[sample]
            x0=pose[qadr].copy();cache={}
            active_support=[support_geoms[b] for b,mask in support_masks.items() if (mask[frame] if fraction==0 else mask[frame+1] if fraction==1 else mask[frame] and mask[frame+1])]
            def values(x):
                if 'x' in cache and np.array_equal(x,cache['x']):return cache['value'],cache['jac']
                data.qpos[:]=pose;data.qpos[qadr]=x;mujoco.mj_forward(m,data)
                values=[];rows=[];ja=np.zeros((3,m.nv));jb=ja.copy();segment=np.zeros(6)
                for ga,gb in pairs:
                    distance=float(mujoco.mj_geomDistance(m,data,ga,gb,.10,segment));values.append(distance-margin)
                    grad=np.zeros(len(qadr))
                    if abs(distance)>1e-10 and distance<.10-1e-10:
                        normal=(segment[3:]-segment[:3])/distance
                        mujoco.mj_jac(m,data,ja,None,segment[:3],int(m.geom_bodyid[ga]));mujoco.mj_jac(m,data,jb,None,segment[3:],int(m.geom_bodyid[gb]))
                        grad=(normal@(jb-ja))[vadr]
                    rows.append(grad)
                for g in geoms:
                    height,point=plane.lowest(data,g);mujoco.mj_jac(m,data,ja,None,point,int(m.geom_bodyid[g]));values.append(height);rows.append(ja[2,vadr].copy())
                for group in active_support:
                    height,point,g=min(((*plane.lowest(data,g),g) for g in group),key=lambda x:x[0])
                    mujoco.mj_jac(m,data,ja,None,point,int(m.geom_bodyid[g]));values.append(a.support_height-height);rows.append(-ja[2,vadr].copy())
                cache.update(x=x.copy(),value=np.array(values),jac=np.array(rows))
                return cache['value'],cache['jac']
            before=values(x0)[0]
            if before.min()>=-1e-6:continue
            local_lo=weights[0]*coordinate_lo[frame]+weights[1]*coordinate_lo[frame+1];local_hi=weights[0]*coordinate_hi[frame]+weights[1]*coordinate_hi[frame+1]
            answer=minimize(lambda x:.5*np.dot(weights_cost,(x-x0)**2),x0,jac=lambda x:weights_cost*(x-x0),
                constraints=[{'type':'ineq','fun':lambda x:values(x)[0],'jac':lambda x:values(x)[1]}],
                bounds=list(zip(local_lo,local_hi)),method='SLSQP',options={'maxiter':250,'ftol':1e-10})
            after=values(answer.x)[0];accepted=bool(after.min()>=-1e-5)
            if accepted:
                delta=answer.x-x0
                for endpoint,weight in [(frame,weights[0]),(frame+1,weights[1])]:
                    qp[endpoint,qadr]=np.clip(qp[endpoint,qadr]+weight*delta/(weights@weights),coordinate_lo[endpoint],coordinate_hi[endpoint])
                repaired_this_sweep+=1
            records.append(dict(sweep=sweep,frame=int(frame),sample=int(sample),time_s=float(dense_times[sample]),before_min_constraint=float(before.min()),after_min_constraint=float(after.min()),
                optimizer_success=bool(answer.success),message=str(answer.message),accepted=accepted,iterations=int(answer.nit),max_joint_change_deg=float(np.rad2deg(abs(answer.x-x0)).max())))
            if len(records)%10==0:print(item['motion_id'],'repaired',sum(r['accepted'] for r in records),'/',len(records),flush=True)
          print(item['motion_id'],'sweep',sweep,'repairs',repaired_this_sweep,flush=True)
          cycle=dict(sweep=sweep,repairs=repaired_this_sweep,velocity_max_rad_s=float(abs(np.diff(qp[:,sel+7],axis=0)/.02).max()),
              acceleration_max_rad_s2=float(abs(np.diff(qp[:,sel+7],n=2,axis=0)/.02**2).max()),root_z_acceleration_peak=float(abs(np.diff(qp[:,2],n=2)/.02**2).max()))
          cycles.append(cycle);print('cycle',json.dumps(cycle),flush=True)
          if repaired_this_sweep==0:break
        dest=a.output/item['motion_id'].replace(':','_');dest.mkdir()
        np.savez_compressed(dest/'motion.npz',qpos_wxyz=qp,timestamps_s=times,source_frame_indices=source,joint_names=names)
        result=dict(motion_id=item['motion_id'],parent_reference=item['reference'],parent_sha256=item['sha256'],full_clip=bool(a.full),
            frames=len(q),modified_frames=int(np.sum(np.any(abs(qp-q)>1e-10,axis=1))),records=records,
            subdivisions=a.subframes,sweeps=a.sweeps,root_and_legs_unchanged=bool(np.array_equal(qp[:,:9],q[:,:9]) and np.array_equal(qp[:,17:],q[:,17:])),
            root_and_head_unchanged=bool(np.array_equal(qp[:,:9],q[:,:9])),root_unchanged=bool(np.array_equal(qp[:,:7],q[:,:7])),all_joints=a.all_joints,
            selected_joint_names=names[sel].tolist(),
            root_z_variable=a.root_z,source_contact_hypotheses=contacts,
            alternating_projection=a.smooth,research_velocity_budget=a.velocity,research_acceleration_budget=a.acceleration,cycles=cycles,
            scope='Nonlinear closest-pose projection; root unchanged; not a trajectory/force validation',
            training_eligible=False)
        (dest/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8');results.append(result)
    (a.output/'report.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print(json.dumps([{k:v for k,v in r.items() if k!='records'} for r in results],indent=2))


if __name__=='__main__':main()
