"""Whole-clip K1 refinement from a nonlinear geometry-repaired seed.

Hard sampled geometry, K1 joint ranges and research time budgets. Optional
nominal force-fit objective is separately disclosed; no policy training.
"""
import argparse,hashlib,json,pickle,shutil,sys
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from motion_pipeline.temporal_ik import TemporalSettings,solve_hinge_trajectory
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates
from motion_pipeline.plane_geometry import PlaneGeometry,nonredundant_floor_points
from motion_pipeline.mesh_separation import MeshSeparation
from motion_pipeline.force_fit_derivatives import FastForceFitResidual
from motion_pipeline.k1_vector_force_fit import K1VectorForceFit
from motion_pipeline.k1_peak_force_fit import K1PeakForceFit
from motion_pipeline.rotation_smoothness import rotation_smoothness
from motion_pipeline.pose_tracking import pose_tracking,point_tracking


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')


class K1ForceFit(FastForceFitResidual):
    def project(self,poses,k):
        frame=self.frames[self.projection_index];self.projection_index+=1
        if frame in getattr(self,'source_flight',set()):
            required=self.required(poses,k);r=required.copy();r[6:]-=np.clip(r[6:],-1.,1.)
            points=[];forces=np.empty((0,3))
        else:r,points,forces=super().project(poses,k)
        self.root_residuals.append(float(np.linalg.norm(r[:3])))
        return r,points,forces

    def evaluate(self,x,jacobian):
        self.root_residuals=[];self.projection_index=0
        r,J,meta=super().evaluate(x,jacobian)
        meta['maximum_root_force_residual_over_bw']=max(self.root_residuals,default=0.)
        norm=r/self.weight
        return self.weight*norm**2,sparse.diags(2*norm)@J if jacobian else None,meta


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--clip',choices=['90_19','85_14'],required=True)
    p.add_argument('--seed',type=Path,required=True);p.add_argument('--batch-id',required=True)
    p.add_argument('--iterations',type=int,default=18);p.add_argument('--free-root',action='store_true')
    p.add_argument('--force-weight',type=float,default=0.);p.add_argument('--all-joints',action='store_true')
    p.add_argument('--floor-margin',type=float,default=0.);p.add_argument('--geometry-tolerance',type=float,default=1e-5)
    p.add_argument('--contacts',type=Path);p.add_argument('--support-height',type=float,default=.008)
    p.add_argument('--fidelity-guard',action='store_true');p.add_argument('--source-flight-only',action='store_true')
    p.add_argument('--root-xyz',action='store_true');p.add_argument('--root-velocity',type=float,default=3.);p.add_argument('--root-acceleration',type=float,default=50.)
    p.add_argument('--window-start',type=int);p.add_argument('--window-end',type=int);p.add_argument('--vector-force',action='store_true')
    p.add_argument('--preserve-fidelity',action='store_true',help='Constrain window mean target position/orientation errors to seed values')
    p.add_argument('--all-floor-corners',action='store_true',help='Constrain near-low hull vertices rather than one support point')
    p.add_argument('--force-deadzone',type=float,default=0.,help='Optional normalized residual vector-norm focus threshold; not an admission threshold')
    p.add_argument('--constraint-stride',type=int,choices=[1,2,4],default=1,help='QP geometry row sampling stride; nonlinear acceptance still checks every 200Hz sample')
    p.add_argument('--floor-corner-scope',choices=['all','physical'],default='all',help='Use all near-floor vertices for physical collision geometry only, or also visual meshes')
    p.add_argument('--root-only',action='store_true',help='Freeze every hinge and optimize only the free root')
    p.add_argument('--linear-force-guard',action='store_true',help='Put raw component and root-force protection into the QP, not only trial rejection')
    p.add_argument('--force-component-goal',type=float,default=1.30)
    p.add_argument('--soft-support-weight',type=float,default=0.,help='Optional source-height hypothesis as an objective instead of a hard support constraint')
    p.add_argument('--force-cap-factor',type=float,default=.95,help='Per-QP raw component cap relative to current peak; trial guards remain unchanged')
    p.add_argument('--force-exploration-factor',type=float,default=1.01,help='Bound intermediate force-fit excursions; final independent admission is unchanged')
    p.add_argument('--joint-indices',type=int,nargs='+',help='Optional explicit K1 hinge subset; all other hinges stay fixed')
    p.add_argument('--force-guard-report',type=Path,help='Use verified whole-clip baseline maxima as force guards, not stricter per-window maxima')
    p.add_argument('--force-guard-relaxation',type=float,default=1.,help='Explicit experimental multiplicative allowance on verified baseline force guards')
    p.add_argument('--joint-velocity',type=float,default=8.,help='Research hinge interval-speed budget, rad/s')
    p.add_argument('--joint-acceleration',type=float,default=200.,help='Research hinge acceleration budget, rad/s^2')
    p.add_argument('--velocity-cost',type=float,default=.02)
    p.add_argument('--acceleration-cost',type=float,default=5e-5)
    p.add_argument('--root-angular-velocity-cost',type=float,default=0.)
    p.add_argument('--root-angular-acceleration-cost',type=float,default=0.)
    p.add_argument('--pose-position-cost',type=float,default=0.)
    p.add_argument('--pose-rotation-cost',type=float,default=0.)
    p.add_argument('--contact-anchors',type=Path)
    p.add_argument('--anchor-cost',type=float,default=0.)
    p.add_argument('--projection-tolerance',type=float,default=1e-6,help='Numerical force-projection QP accuracy, not a physical acceptance threshold')
    p.add_argument('--prune-floor-rows',action='store_true',help='Discard only tangent floor rows implied inside the current trust box')
    p.add_argument('--trust-radius',type=float,default=.15);a=p.parse_args()
    assert not(a.root_xyz and a.free_root)
    assert a.force_guard_relaxation>=1.
    assert a.joint_velocity>0 and a.joint_acceleration>0 and a.velocity_cost>=0 and a.acceleration_cost>=0
    assert a.root_angular_velocity_cost>=0 and a.root_angular_acceleration_cost>=0
    assert a.pose_position_cost>=0 and a.pose_rotation_cost>=0
    assert a.anchor_cost>=0 and (not a.anchor_cost or a.contact_anchors)
    assert 0<a.projection_tolerance<=1e-4
    assert not a.prune_floor_rows or a.all_floor_corners
    assert not (a.root_angular_velocity_cost or a.root_angular_acceleration_cost) or a.free_root
    assert not a.root_only or a.free_root
    assert not a.linear_force_guard or a.force_deadzone>0
    assert not a.soft_support_weight or (a.contacts and a.constraint_stride==1)
    assert not a.preserve_fidelity or a.fidelity_guard
    assert a.batch_id.startswith('run_') and Path(a.batch_id).name==a.batch_id
    index=json.loads((ROOT/'data/indexes/retargeting/run_20261217_k1_pair_geometry_review_v1/manifest.json').read_text('utf-8'))
    item=next(i for i in index['references'] if i['motion_id']=='cmu:'+a.clip)
    parent=(ROOT/item['reference']).parent.parent
    assert sha(ROOT/item['reference'])==item['sha256']
    out=parent.parent/a.batch_id;out.mkdir(parents=True,exist_ok=False)
    with np.load(parent/'trace.npz') as z:trace={k:z[k].copy() for k in z.files}
    with np.load(a.seed) as z:
        q=z['qpos_wxyz'].astype(float).copy();times=z['timestamps_s'];source=z['source_frame_indices'];names=z['joint_names']
    assert np.array_equal(times,trace['timestamps_s']) and np.array_equal(source,trace['source_frame_indices'])
    full_q=q.copy();full_times=times.copy();full_source=source.copy();full_trace={k:v.copy() for k,v in trace.items()}
    window=a.window_start is not None or a.window_end is not None
    start=a.window_start if a.window_start is not None else 0;end=a.window_end if a.window_end is not None else len(q)-1
    assert 0<=start<end<len(q) and end-start>=4
    if window:
        original_count=len(q);q=q[start:end+1];times=times[start:end+1];source=source[start:end+1]
        trace={k:(v[start:end+1].copy() if v.ndim and v.shape[0]==original_count else v.copy()) for k,v in trace.items()}
    xml=ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml'
    m=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(m);plane=PlaneGeometry(m);separation=MeshSeparation(m,margin=.0003)
    selected=np.arange(22) if a.all_joints else np.arange(2,10)
    if a.root_only:selected=np.array([],dtype=int)
    if a.root_xyz and not a.all_joints:selected=np.array([],dtype=int)
    if a.joint_indices is not None:
        assert not a.root_only and len(set(a.joint_indices))==len(a.joint_indices) and all(0<=j<22 for j in a.joint_indices)
        selected=np.array(a.joint_indices,dtype=int)
    coords=TrajectoryCoordinates(m,q,selected,'free' if a.free_root else 'xyz' if a.root_xyz else 'fixed')
    initial=coords.initial.copy();n,dim=initial.shape
    support_masks={};support_groups={};source_plan=None
    if a.contacts:
        source_plan=json.loads(a.contacts.read_text('utf-8'))
        assert source_plan['robot']=='booster_k1' and source_plan['motion_id']=='cmu:'+a.clip
        assert source_plan['seed_sha256']==sha(a.seed.resolve())
        assert np.array_equal(full_source,source_plan['source_frame_indices'])
        assert sha(ROOT/source_plan['source'])==source_plan['source_sha256']
        for body,frames in source_plan['support_frames'].items():
            mask=np.zeros(len(full_q),dtype=bool);mask[frames]=True;mask=mask[start:end+1]
            if a.source_flight_only:continue
            support_masks[body]=mask
            support_groups[body]=[g for g in plane.geoms if m.geom_bodyid[g]==m.body(body).id and (m.geom_contype[g] or m.geom_conaffinity[g])]
            assert support_groups[body]
    mapping=json.loads((parent/'mapping.json').read_text('utf-8'))
    targets=trace['scaled_target_positions_m'];target_names=trace['scaled_target_names'].tolist()
    names_human=trace['human_joint_names'].tolist();human_quats=trace['human_quaternions_wxyz']
    target_quats={body:(Rotation.from_quat(human_quats[:,names_human.index(entry[0])],scalar_first=True)*Rotation.from_quat(entry[4],scalar_first=True)) for body,entry in mapping['ik_match_table2'].items()}
    pose_tasks=[(m.body(body).id,targets[:,target_names.index(entry[0])],target_quats[body],bool(entry[1]),bool(entry[2])) for body,entry in mapping['ik_match_table2'].items()]
    anchor_tasks=[]
    if a.contact_anchors:
        anchors=json.loads(a.contact_anchors.read_text('utf-8'))
        assert anchors['motion_id']=='cmu:'+a.clip and anchors['seed_sha256']==sha(a.seed.resolve())
        assert anchors['model_sha256']==sha(xml) and anchors['source_sha256']==sha(ROOT/anchors['source'])
        assert np.array_equal(anchors['source_frame_indices'],full_source)
        for task in anchors['tasks']:
            i=task['frame'];assert 0<=i<len(full_q)
            if start<=i<=end:
                local=np.asarray(task['local_point_m']);target=np.asarray(task['target_world_m']);weight=task['confidence']
                assert local.shape==target.shape==(3,) and np.isfinite(local).all() and np.isfinite(target).all() and 0<weight<=1
                anchor_tasks.append((i-start,m.body(task['body']).id,local,target,weight))
        shutil.copyfile(a.contact_anchors,out/'contact_anchors.json')
    def fidelity(poses):
        pos=[];rot=[]
        for i,pose in enumerate(poses):
            data.qpos[:]=pose;mujoco.mj_forward(m,data)
            for body,entry in mapping['ik_match_table2'].items():
                b=m.body(body).id;pos.append(float(np.linalg.norm(data.xpos[b]-targets[i,target_names.index(entry[0])])))
                rot.append(float((target_quats[body][i].inv()*Rotation.from_quat(data.xquat[b],scalar_first=True)).magnitude()))
        return dict(mean_position_error_m=float(np.mean(pos)),mean_orientation_error_rad=float(np.mean(rot)))
    initial_fidelity=fidelity(q)
    fidelity_gradient_checked=False
    assert names.tolist()==[m.joint(i).name for i in range(1,m.njnt)]
    for path in [Path(__file__),ROOT/'motion_pipeline/temporal_ik.py',ROOT/'motion_pipeline/trajectory_coordinates.py',
                 ROOT/'motion_pipeline/plane_geometry.py',ROOT/'motion_pipeline/mesh_separation.py',
                 ROOT/'motion_pipeline/force_fit_residual.py',ROOT/'motion_pipeline/force_fit_derivatives.py',ROOT/'motion_pipeline/trajectory_rates.py']:
        shutil.copyfile(path,out/('producer.py' if path==Path(__file__) else path.name))
    for module_name in ['k1_vector_force_fit.py','k1_peak_force_fit.py']:
        shutil.copyfile(ROOT/'motion_pipeline'/module_name,out/module_name)
    shutil.copyfile(ROOT/'motion_pipeline/rotation_smoothness.py',out/'rotation_smoothness.py')
    shutil.copyfile(ROOT/'motion_pipeline/pose_tracking.py',out/'pose_tracking.py')
    fitter=None;force_initial=None;initial_force_cache=None;force_limits=None
    if a.force_weight:
        fm=mujoco.MjModel.from_xml_path(str(xml))
        force_frames=range(1,n-1) if window else range(n)
        force_class=K1PeakForceFit if a.force_deadzone else K1VectorForceFit if a.vector_force else K1ForceFit
        fitter=force_class(fm,coords,.02,force_frames,weight=a.force_weight,margin=.015)
        fitter.projection_tolerance=a.projection_tolerance
        assert a.force_deadzone>=0 and (not a.force_deadzone or a.vector_force)
        fitter.deadzone=a.force_deadzone
        fitter.linearize_all_forces=a.linear_force_guard
        fitter.source_flight={i-start for i in source_plan['flight_frames'] if start<=i<=end} if source_plan else set()
        fr,fj,force_initial=fitter.evaluate(initial,True)
        k=force_frames[int(np.argmax(np.linalg.norm(fr.reshape(-1,m.nv),axis=1)))] if a.force_deadzone else n//2
        col=k*dim+(2 if a.free_root else 0);eps=2e-6;xp=initial.copy();xm=initial.copy();xp.ravel()[col]+=eps;xm.ravel()[col]-=eps
        numerical=(fitter.evaluate(xp,False)[0]-fitter.evaluate(xm,False)[0])/(2*eps)
        err=float(abs(numerical-fj[:,col].toarray().ravel()).max());scale=max(1.,float(abs(numerical).max()),float(abs(fj[:,col].data).max(initial=0)))
        write(out/'force_derivative_check.json',dict(max_absolute_error=err,relative_error=err/scale,frame_in_window=k,
            policy='Largest active residual frame' if a.force_deadzone else 'Window midpoint',initial=force_initial))
        assert err<.02 or err/scale<.005,('force-fit derivative',err,err/scale)
        initial_force_cache=(fr,fj,force_initial)
        force_limits=dict(component=force_initial['maximum_residual_component']*a.force_exploration_factor,
                          root=force_initial['maximum_root_force_residual_over_bw']*a.force_exploration_factor)
        if a.force_guard_report:
            guard=json.loads(a.force_guard_report.read_text('utf-8'));assert guard['model_sha256']==sha(xml)
            record=next(v for v in guard['results'] if v['motion_id']=='cmu:'+a.clip)
            ref=ROOT/record['reference'];assert sha(ref)==record['sha256']
            with np.load(ref) as z:assert np.array_equal(np.c_[z['root_pos_w'],z['root_quat_w'],z['joint_pos']],full_q.astype(np.float32))
            force_limits=dict(component=record['component_peak']*a.force_guard_relaxation,root=record['root_force_residual_peak_over_bw']*a.force_guard_relaxation)
            shutil.copyfile(a.force_guard_report,out/'force_guard_baseline.json')
    def evaluate(x,jacobian):
        nonlocal fidelity_gradient_checked,initial_force_cache
        rr=[];cc=[];vv=[];hh=[];minfloor=np.inf;minself=np.inf;floorv=0.;selfv=0.;maxsupport=0.;supportv=0.
        sr=[];sc=[];sv=[];support_residual=[]
        jp=np.zeros((3,m.nv))
        def add(endpoints,maps,gradient,bound):
            row=len(hh);nonzero=False
            for endpoint,T in zip(endpoints,maps):
                g=gradient@T;nz=np.flatnonzero(abs(g)>1e-12)
                if len(nz):nonzero=True
                rr.extend([row]*len(nz));cc.extend((endpoint*dim+nz).tolist());vv.extend(g[nz].tolist())
            if nonzero:hh.append(bound)
            # All fixed geometry is still included in nonlinear metrics below.
        for sample in range((n-1)*4+1):
            i=min(sample//4,n-2);f=(sample-i*4)/4
            sample_jacobian=jacobian and sample%a.constraint_stride==0
            if f==0.:
                pose=coords.pose(i,x[i]);endpoints=[i];maps=[coords.velocity_map(i,x[i])] if sample_jacobian else None
            elif f==1.:
                pose=coords.pose(i+1,x[i+1]);endpoints=[i+1];maps=[coords.velocity_map(i+1,x[i+1])] if sample_jacobian else None
            else:
                pose,A,B=coords.interpolate(i,f,x,sample_jacobian);endpoints=[i,i+1];maps=[A,B]
            data.qpos[:]=pose;mujoco.mj_forward(m,data)
            floor_margin=0. if window and all(e<2 or e>=n-2 for e in endpoints) else a.floor_margin
            rotation_cache={}
            for g in plane.geoms:
                height,point=plane.lowest(data,g);minfloor=min(minfloor,height);floorv+=max(floor_margin-height,0.)**2
                if sample_jacobian and height<.025:
                    corners=a.all_floor_corners and (a.floor_corner_scope=='all' or m.geom_contype[g] or m.geom_conaffinity[g])
                    points=plane.near_floor_points(data,g) if corners else [point]
                    if corners and a.prune_floor_rows:
                        body=int(m.geom_bodyid[g])
                        if body not in rotation_cache:
                            jpbody=np.zeros((3,m.nv));jrbody=np.zeros_like(jpbody);mujoco.mj_jacBody(m,data,jpbody,jrbody,body)
                            rotation_cache[body]=np.hstack([jrbody@T for T in maps])
                        points=nonredundant_floor_points(points,point,rotation_cache[body],a.trust_radius)
                    for support_point in points:
                        mujoco.mj_jac(m,data,jp,None,support_point,int(m.geom_bodyid[g]));add(endpoints,maps,-jp[2],float(support_point[2])-floor_margin)
            for body,mask in support_masks.items():
                active=bool(mask[i]) if f==0 else bool(mask[i+1]) if f==1 else bool(mask[i] and mask[i+1])
                if not active:continue
                height,point,g=min(((*plane.lowest(data,g),g) for g in support_groups[body]),key=lambda v:v[0])
                maxsupport=max(maxsupport,height);supportv+=max(height-a.support_height,0.)**2
                if a.soft_support_weight:
                    row=len(support_residual);support_residual.append(a.soft_support_weight*max(height-a.support_height,0.))
                    if sample_jacobian and height>a.support_height:
                        mujoco.mj_jac(m,data,jp,None,point,int(m.geom_bodyid[g]))
                        for endpoint,T in zip(endpoints,maps):
                            grad=a.soft_support_weight*jp[2]@T;nz=np.flatnonzero(abs(grad)>1e-12)
                            sr.extend([row]*len(nz));sc.extend((endpoint*dim+nz).tolist());sv.extend(grad[nz].tolist())
                elif sample_jacobian:
                    mujoco.mj_jac(m,data,jp,None,point,int(m.geom_bodyid[g]));bound=a.support_height-height
                    add(endpoints,maps,jp[2],bound if bound>=0 else .5*bound)
            grads,h,minimum,violation,_=separation.query(data,np.arange(m.nv),sample_jacobian)
            minself=min(minself,minimum);selfv+=violation
            if sample_jacobian:
                for grad,bound in zip(grads,h):add(endpoints,maps,grad,bound)
        meta=dict(min_variable_mesh_clearance_m=minfloor,minimum_self_distance_m=minself,
                  geometry_violation_squared=floorv+(0. if a.soft_support_weight else supportv),collision_violation_squared=selfv)
        if a.preserve_fidelity:meta['quality_guard_ok']=minfloor>=0. and minself>=0.
        if support_masks:
            meta.update(max_support_height_m=maxsupport,support_height_violation_squared=supportv)
            if not a.soft_support_weight:meta['support_height_limit_m']=a.support_height
        G=sparse.csc_matrix((vv,(rr,cc)),shape=(len(hh),n*dim))
        r=np.empty(0);J=sparse.csc_matrix((0,n*dim)) if jacobian else None
        if fitter:
            if jacobian and initial_force_cache is not None and np.array_equal(x,initial):
                r,J,fm=initial_force_cache;initial_force_cache=None
            else:r,J,fm=fitter.evaluate(x,jacobian)
            meta['force_fit']=fm
            if jacobian and a.linear_force_guard:
                raw,physical_J=fitter.physical_linearization
                cap=max(a.force_component_goal,a.force_cap_factor*fm['maximum_residual_component'])
                guards=[physical_J,-physical_J];limits=[cap-raw.ravel(),cap+raw.ravel()]
                for k,rr in enumerate(raw):
                    root_J=physical_J[k*m.nv:k*m.nv+3]
                    guards.extend([root_J,-root_J]);limits.extend([np.full(3,.1),np.full(3,.1)])
                    length=np.linalg.norm(rr[:3])
                    if length<1e-8:continue
                    guards.append(sparse.csc_matrix(rr[:3].reshape(1,3)/length)@physical_J[k*m.nv:k*m.nv+3])
                    limits.append(np.array([.99*force_limits['root']-length]))
                G=sparse.vstack([G,*guards],format='csc');hh.extend(np.concatenate(limits).tolist())
            meta['quality_guard_ok']=meta.get('quality_guard_ok',True) and bool(fm['maximum_residual_component']<=force_limits['component']+1e-6 and
                fm['maximum_root_force_residual_over_bw']<=force_limits['root']+1e-6)
        if a.fidelity_guard:
            fd=fidelity(np.array([coords.pose(i,x[i]) for i in range(n)]));meta['fidelity']=fd
            pos_slack=1e-8 if a.preserve_fidelity else .02
            rot_slack=1e-8 if a.preserve_fidelity else np.deg2rad(5)
            meta['quality_guard_ok']=meta.get('quality_guard_ok',True) and fd['mean_position_error_m']<=initial_fidelity['mean_position_error_m']+pos_slack and fd['mean_orientation_error_rad']<=initial_fidelity['mean_orientation_error_rad']+rot_slack
            if jacobian and a.preserve_fidelity:
                pg=np.zeros((n,dim));rg=np.zeros((n,dim));jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
                denominator=n*len(mapping['ik_match_table2'])
                for i in range(n):
                    data.qpos[:]=coords.pose(i,x[i]);mujoco.mj_forward(m,data);T=coords.velocity_map(i,x[i])
                    for body,entry in mapping['ik_match_table2'].items():
                        b=m.body(body).id;mujoco.mj_jacBody(m,data,jp,jr,b)
                        delta=data.xpos[b]-targets[i,target_names.index(entry[0])];length=np.linalg.norm(delta)
                        if length>1e-10:pg[i]+=(delta/length)@jp@T/denominator
                        rv=(target_quats[body][i].inv()*Rotation.from_quat(data.xquat[b],scalar_first=True)).as_rotvec();angle=np.linalg.norm(rv)
                        if angle>1e-10:rg[i]+=target_quats[body][i].apply(rv/angle)@jr@T/denominator
                G=sparse.vstack([G,sparse.csc_matrix(pg.reshape(1,-1)),sparse.csc_matrix(rg.reshape(1,-1))],format='csc')
                # Leave inward room for nonlinear FK curvature; tangent-only
                # constraints otherwise force tiny line-search steps at equality.
                curvature_scale=(a.trust_radius/.003)**2
                pos_buffer=min(5e-5*curvature_scale,.1*a.trust_radius*float(abs(pg).sum()))
                rot_buffer=min(1e-4*curvature_scale,.1*a.trust_radius*float(abs(rg).sum()))
                hh.extend([initial_fidelity['mean_position_error_m']-fd['mean_position_error_m']-pos_buffer,
                           initial_fidelity['mean_orientation_error_rad']-fd['mean_orientation_error_rad']-rot_buffer])
                if not fidelity_gradient_checked:
                    k=n//2;eps=2e-6;numerical=[]
                    for c in range(dim):
                        xp=x.copy();xm=x.copy();xp[k,c]+=eps;xm[k,c]-=eps
                        fp=fidelity(np.array([coords.pose(i,xp[i]) for i in range(n)]));fm=fidelity(np.array([coords.pose(i,xm[i]) for i in range(n)]))
                        numerical.append([(fp[key]-fm[key])/(2*eps) for key in ['mean_position_error_m','mean_orientation_error_rad']])
                    error=float(abs(np.array(numerical).T-np.vstack([pg[k],rg[k]])).max())
                    write(out/'fidelity_derivative_check.json',dict(max_absolute_error=error,frame_in_window=k))
                    assert error<2e-6,('fidelity gradient',error)
                    fidelity_gradient_checked=True
        if support_residual:
            r=np.r_[r,support_residual]
            if jacobian:J=sparse.vstack([J,sparse.csc_matrix((sv,(sr,sc)),shape=(len(support_residual),n*dim))],format='csc')
        if a.root_angular_velocity_cost or a.root_angular_acceleration_cost:
            angular_r,angular_J=rotation_smoothness(coords,x,.02,a.root_angular_velocity_cost,a.root_angular_acceleration_cost,jacobian)
            r=np.r_[r,angular_r]
            if jacobian:J=sparse.vstack([J,angular_J],format='csc')
        if a.pose_position_cost or a.pose_rotation_cost:
            pose_r,pose_J=pose_tracking(m,coords,x,pose_tasks,a.pose_position_cost,a.pose_rotation_cost,jacobian)
            r=np.r_[r,pose_r]
            if jacobian:J=sparse.vstack([J,pose_J],format='csc')
        if a.anchor_cost:
            anchor_r,anchor_J=point_tracking(m,coords,x,anchor_tasks,a.anchor_cost,jacobian)
            r=np.r_[r,anchor_r]
            if jacobian:J=sparse.vstack([J,anchor_J],format='csc')
        return r,J,G,np.array(hh),meta
    count=len(selected)
    root_prefix=6 if a.free_root else 3 if a.root_xyz else 0
    settings=TemporalSettings(dt=.02,velocity_budget=tuple(([a.root_velocity]*3+[6.]*3 if a.free_root else [a.root_velocity]*3 if a.root_xyz else [])+[a.joint_velocity]*count),
        acceleration_budget=tuple(([a.root_acceleration]*3+[200.]*3 if a.free_root else [a.root_acceleration]*3 if a.root_xyz else [])+[a.joint_acceleration]*count),
        reference_cost=tuple([50.]*root_prefix+[1.]*count),
        velocity_cost=a.velocity_cost,acceleration_cost=a.acceleration_cost,trust_radius=a.trust_radius,iterations=a.iterations,
        free_start=not window,free_end=not window,qp_max_iter=50000,qp_eps=1e-5,qp_objective_scale=.001,
        geometry_tolerance_m=a.geometry_tolerance,line_search_alphas=tuple(2.**(-i) for i in range(13)))
    bounds=m.jnt_range[selected+1].copy()
    if a.free_root:bounds=np.vstack([np.tile([-1000.,1000.],(3,1)),np.tile([-.25,.25],(3,1)),bounds])
    if a.root_xyz:bounds=np.vstack([np.tile([-1000.,1000.],(3,1)),bounds])
    lower=np.broadcast_to(bounds[:,0],initial.shape).copy();upper=np.broadcast_to(bounds[:,1],initial.shape).copy()
    if a.free_root or a.root_xyz:lower[:,:3]=q[:,:3]-.15;upper[:,:3]=q[:,:3]+.15
    write(out/'settings.json',dict(settings=asdict(settings),free_root=a.free_root,force_weight=a.force_weight,
        force_power=2,geometry_subdivisions=4,geometry_constraint_stride=a.constraint_stride,self_margin_m=.0003,ground_margin_m=0.,selected_joints=names[selected].tolist(),
        floor_margin_m=a.floor_margin,geometry_tolerance_m=a.geometry_tolerance,source_contacts=str(a.contacts),support_height_max_m=a.support_height,soft_support_weight=a.soft_support_weight,
        fidelity_initial=initial_fidelity,fidelity_guard=a.fidelity_guard,
        vector_force=a.vector_force,force_deadzone=a.force_deadzone,force_exploration_factor=a.force_exploration_factor,preserve_fidelity=a.preserve_fidelity,all_floor_corners=a.all_floor_corners,floor_corner_scope=a.floor_corner_scope,root_only=a.root_only,linear_force_guard=a.linear_force_guard,force_component_goal=a.force_component_goal,force_cap_factor=a.force_cap_factor,
        force_guard_limits=force_limits,force_guard_report=str(a.force_guard_report),
        force_guard_relaxation=a.force_guard_relaxation,
        root_angular_velocity_cost=a.root_angular_velocity_cost,root_angular_acceleration_cost=a.root_angular_acceleration_cost,
        pose_position_cost=a.pose_position_cost,pose_rotation_cost=a.pose_rotation_cost,
        contact_anchors=str(a.contact_anchors),anchor_cost=a.anchor_cost,
        projection_tolerance=a.projection_tolerance,
        prune_floor_rows=a.prune_floor_rows,
        note='K1-independent full-clip extension. Research budgets, not actuator speed ratings.'))
    def checkpoint(x,hist):
        poses=np.array([coords.pose(i,x[i]) for i in range(n)])
        with (out/'checkpoint.partial').open('wb') as f:np.savez_compressed(f,qpos_wxyz=poses,timestamps_s=times,source_frame_indices=source,joint_names=names)
        (out/'checkpoint.partial').replace(out/'checkpoint.npz');write(out/'optimization.json',hist)
    answer,history=solve_hinge_trajectory(initial,lower,upper,evaluate,settings,
        progress=lambda e:print(a.clip,json.dumps(e),flush=True),checkpoint=checkpoint)
    poses=np.array([coords.pose(i,answer[i]) for i in range(n)]);window_fidelity_final=fidelity(poses)
    full_q[start:end+1]=poses;poses=full_q;times=full_times;source=full_source;trace=full_trace;trace['qpos_wxyz']=poses
    np.savez_compressed(out/'trace.npz',**trace)
    np.savez_compressed(out/'robot_motion.npz',qpos_wxyz=poses,timestamps_s=times,source_frame_indices=source,joint_names=names,fps=np.array([50.]))
    rot=Rotation.from_quat(poses[:,3:7],scalar_first=True);w=(rot[1:]*rot[:-1].inv()).as_rotvec()/.02;w=np.vstack([w[0],(w[:-1]+w[1:])/2,w[-1]])
    refdir=out/'reference';refdir.mkdir();ref=refdir/f'cmu{a.clip}_K1_50fps.npz'
    np.savez_compressed(ref,fps=np.array([50.]),joint_names=names,joint_pos=poses[:,7:].astype(np.float32),
        joint_vel=np.gradient(poses[:,7:],.02,axis=0).astype(np.float32),root_pos_w=poses[:,:3].astype(np.float32),root_quat_w=poses[:,3:7].astype(np.float32),
        root_lin_vel_w=np.gradient(poses[:,:3],.02,axis=0).astype(np.float32),root_ang_vel_w=w.astype(np.float32))
    with (out/'robot_motion.pkl').open('wb') as f:pickle.dump(dict(fps=50.,root_pos=poses[:,:3],root_rot=poses[:,[4,5,6,3]],dof_pos=poses[:,7:]),f)
    write(out/'optimization.json',history);shutil.copyfile(parent/'mapping.json',out/'mapping.json')
    inputs=[parent/'trace.npz',parent/'report.json',a.seed.resolve(),xml,Path(__file__),ROOT/'motion_pipeline/rotation_smoothness.py']
    inputs.append(ROOT/'motion_pipeline/pose_tracking.py')
    if a.contact_anchors:inputs.append(a.contact_anchors.resolve())
    if a.force_guard_report:inputs.append(a.force_guard_report.resolve())
    if a.contacts:
        inputs.append(a.contacts.resolve());shutil.copyfile(a.contacts,out/'source_contacts.json')
    if a.vector_force:
        module=ROOT/'motion_pipeline/k1_vector_force_fit.py';inputs.append(module)
    if a.force_deadzone:
        module=ROOT/'motion_pipeline/k1_peak_force_fit.py';inputs.append(module)
    write(out/'report.json',dict(method='K1 nonlinear projection seed followed by full-clip constrained GN/OSQP refinement',
        parent=str(parent.relative_to(ROOT)),frames=len(poses),training_eligible=False,force_initial=force_initial,
        modification_window_frames=[start,end],window_boundaries_fixed=window,root_xyz_only=a.root_xyz,
        input_hashes={p.relative_to(ROOT).as_posix():(sha(out/'producer.py') if p==Path(__file__) else sha(out/p.name) if p.suffix=='.py' and (out/p.name).exists() else sha(p)) for p in inputs},parameters=asdict(settings),
        force_weight=a.force_weight,root_policy='free +/-15cm, relative rotation +/-0.25rad' if a.free_root else 'root XYZ only; rotations and all joints fixed' if a.root_xyz and not len(selected) else 'fixed root; selected K1 joints',
        log_units='Generic scalar log names *_rad* cover mixed coordinate units; root XYZ is m, joints/rotation offsets rad. Recompute physical angular rates separately.',
        checkpoint_scope='window only; full exported robot_motion/reference always contains the complete clip',
        force_frame_policy='Interior three-point centers only when windowed; fixed endpoints audited using the complete exported clip',
        fidelity_initial=initial_fidelity,fidelity_final=window_fidelity_final,source_contacts=source_plan,
        limitations=['No K1 training loader or closed-loop validation','Sampled geometry is not a continuous-time certificate','Force fit is nominal candidate-contact diagnosis, not true dynamics proof']))
    write(out/'integrity.json',{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()})
    idx=ROOT/'data/indexes/retargeting'/a.batch_id;idx.mkdir(parents=True,exist_ok=False)
    write(idx/'manifest.json',dict(robot='booster_k1',references=[dict(motion_id='cmu:'+a.clip,output_dir=out.relative_to(ROOT).as_posix(),
        reference=ref.relative_to(ROOT).as_posix(),sha256=sha(ref),frames=len(poses),training_eligible=False)]))


if __name__=='__main__':main()
