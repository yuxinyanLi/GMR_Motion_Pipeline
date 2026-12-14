"""90_19: joint multi-frame IK with fixed boundaries and explicit time budgets.

Budget values are research settings, not verified actuator/training limits.
All source frames are retained; optional root height and contact tasks are explicit.
"""
import argparse,copy,csv,hashlib,importlib.metadata,json,shutil,sys,xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import mink,mujoco,numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.temporal_ik import TemporalSettings,solve_hinge_trajectory
from motion_pipeline.mesh_separation import MeshSeparation
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates
from motion_pipeline.subframe_geometry import SubframeGeometry
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.centroidal_force import CentroidalForce
from motion_pipeline.hand_load_path import HandLoadPath


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,help='Owning motion run with its own human trace, mapping and provenance; default 90_19')
    parser.add_argument('--clock-report',type=Path,help='Independently verified native clock report whose NPZ hash must match this source')
    parser.add_argument('--start',type=int,default=270);parser.add_argument('--end',type=int,default=490)
    parser.add_argument('--scope',choices=['arms','upper_body','all_hinges'],default='arms')
    parser.add_argument('--root-z',action='store_true',help='Allow root height as well as selected hinges; root xy and orientation stay fixed')
    parser.add_argument('--free-root',action='store_true',help='Allow bounded root XYZ and relative SO(3) offsets; preserve original joint limits')
    parser.add_argument('--subframes',type=int,default=1)
    parser.add_argument('--subframe-refinement',type=Path,help='Whole-clip interpolation report selecting violated intervals and neighbors; omit for all intervals')
    parser.add_argument('--collisions',action='store_true')
    parser.add_argument('--anchors',type=Path,help='Frozen inferred static material-point targets from audit_cmu90_19_contacts.py')
    parser.add_argument('--contact-cost',type=float,default=80.)
    parser.add_argument('--contact-height-max',type=float,default=0.,help='If positive, constrain inferred support body physical collision surface near the plane')
    parser.add_argument('--robot-model',type=Path)
    parser.add_argument('--soft-limit-factor',type=float,default=1.)
    parser.add_argument('--free-start',action='store_true',help='Full clip only; optimize the initial poses as well')
    parser.add_argument('--free-end',action='store_true',help='Full clip only; optimize final poses without imposing rest')
    parser.add_argument('--centroidal-force',action='store_true',help='Necessary nominal net-force and unforced-flight conditions; not a full dynamics proof')
    parser.add_argument('--source-support-flight-override',action='store_true',help='Explicit source support hypotheses override geometry-only flight; requires a source-matched plan')
    parser.add_argument('--trust-radius',type=float,default=.25)
    parser.add_argument('--qp-max-iter',type=int,default=15000)
    parser.add_argument('--qp-eps',type=float,default=1e-6)
    parser.add_argument('--geometry-tolerance-m',type=float,default=1e-5,help='Nonlinear intermediate-step tolerance; final independent audit still required')
    parser.add_argument('--hand-load-path',action='store_true',help='90_19 diagnosed hand-only support window: motor-effort-scaled joint/contact alignment')
    parser.add_argument('--seed',type=Path)
    parser.add_argument('--sampled-trace',type=Path,help='Explicit new time-grid human FK trace; keep its report and source/model hashes')
    parser.add_argument('--target-corrections',type=Path,help='Explicit phase-local XY offsets on mapped targets; experimental, inferred phases')
    parser.add_argument('--stationary-end',action='store_true',help='Full-clip only: allow final posture changes while requiring zero final selected-coordinate difference')
    parser.add_argument('--output',type=Path,default=ROOT/'evaluation/diagnostics/cmu90_19_temporal_arms_v1')
    parser.add_argument('--iterations',type=int,default=25)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,out/'producer.py')
    for name in ['temporal_ik.py','trajectory_coordinates.py','subframe_geometry.py','plane_geometry.py','mesh_separation.py','centroidal_force.py','hand_load_path.py','trajectory_rates.py','support_target_correction.py','contact_targets.py']:
        shutil.copyfile(ROOT/'motion_pipeline'/name,out/('optimizer.py' if name=='temporal_ik.py' else name))
    shutil.copyfile(ROOT/'motion_pipeline/temporal_ik.py',out/'temporal_ik.py')
    (out/'arguments.json').write_text(json.dumps({key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},indent=2),encoding='utf-8')
    parent=(args.parent or ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2').resolve()
    r=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    clip=parent.parent.name
    if args.hand_load_path and clip!='cmu_90_19':raise ValueError('Hand-load-path phase is validated only for the diagnosed 90_19 window')
    timing_status=r['time'].get('timing_status','unverified_declared_source_clock')
    if args.clock_report:
        clock=json.loads(args.clock_report.read_text(encoding='utf-8'))
        assert clock['npz_sha256']==sha(Path(r['source_path'])) and clock['status']=='native_clock_verified_120fps'
        timing_status=clock['status']
    # Saved FK is the experiment input; historical producer sources may evolve.
    # Record drift rather than pretending the old trace was produced by new code.
    historical_drift={k:{'recorded':v,'current':sha(ROOT/k) if (ROOT/k).is_file() else None} for k,v in r['input_hashes'].items() if not (ROOT/k).is_file() or sha(ROOT/k)!=v}
    assert sha(Path(r['source_path']))==r['source']['sha256']
    with np.load(parent/'trace.npz',allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    if args.sampled_trace:
        with np.load(args.sampled_trace,allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    original_q=np.asarray(t['qpos_wxyz'],dtype=np.float64);q=original_q.copy()
    if args.seed:
        with np.load(args.seed,allow_pickle=False) as z:
            assert np.array_equal(z['source_frame_indices'],t['source_frame_indices'])
            q=np.asarray(z['qpos_wxyz'],dtype=np.float64).copy()
    indices=np.arange(args.start,args.end+1);names=t['robot_joint_names'].tolist()
    selected=[j for j,n in enumerate(names) if args.scope=='all_hinges' or any(s in n for s in ['shoulder','elbow','wrist']) or (args.scope=='upper_body' and n.startswith('waist_'))]
    xml=(args.robot_model or ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml').resolve();params.ROBOT_XML_DICT['unitree_g1']=xml
    params.IK_CONFIG_DICT['smplx']['unitree_g1']=parent/'mapping.json'
    with (out/'setup.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
        s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=r['human_adapter']['height_proxy_m'],verbose=False)
    assert not(args.root_z and args.free_root)
    model=s.model;conf=mink.Configuration(model)
    coordinates=TrajectoryCoordinates(model,q[indices],selected,'free' if args.free_root else 'z' if args.root_z else 'fixed')
    dimension=coordinates.dimension
    centroidal=None
    if args.centroidal_force:
        assert args.free_root and args.start==0 and args.end==len(q)-1
        centroidal=CentroidalForce(model,coordinates,float(np.median(np.diff(t['timestamps_s']))))
    load_path=HandLoadPath(model,coordinates,t['timestamps_s'][indices]) if args.hand_load_path else None
    refinement=None
    if args.subframe_refinement:
        assert args.start==0 and args.end==len(q)-1
        refinement_document=json.loads(args.subframe_refinement.read_text(encoding='utf-8'))
        if args.seed:assert refinement_document['motion_sha256']==sha(args.seed)
        refinement=refinement_document['refinement_intervals_with_two_frame_neighbors']
    subgeometry=SubframeGeometry(model,coordinates,args.subframes,refinement) if args.subframes>1 else None
    contact_document=json.loads(args.anchors.read_text(encoding='utf-8')) if args.anchors else None
    if contact_document:assert contact_document['source_sha256']==r['source']['sha256']
    anchor_fps=float(contact_document.get('fps',60)) if contact_document else 60.
    def interval(anchor):return anchor.get('start_time_s',anchor['start_output_frame']/anchor_fps),anchor.get('end_time_s',anchor['end_output_frame']/anchor_fps)
    contacts=[[] for _ in indices];support_geoms=[set() for _ in indices];plane=PlaneGeometry(model)
    if contact_document:
        for a in contact_document['anchors']:
            for local,i in enumerate(indices):
                start_time,end_time=interval(a)
                if start_time-1e-8<=t['timestamps_s'][i]<=end_time+1e-8:
                    if not a.get('height_only',False):contacts[local].append((model.body(a['body']).id,np.array(a['body_local_point']),np.array(a['world_target'])))
                    if args.contact_height_max:support_geoms[local].add(tuple(plane.support_geoms(a['body'],a['kind'])))
    if args.source_support_flight_override:
        assert centroidal is not None and contact_document is not None
        assert abs(float(contact_document['fps'])-1/centroidal.dt)<1e-8
        assert np.array_equal(np.asarray(contact_document['source_frame_indices']),t['source_frame_indices'])
        for i in contact_document['source_flight_frames']:centroidal.flight[int(i)]=True
        for local,groups in enumerate(support_geoms):
            if groups:centroidal.flight[local]=False
        for anchor in contact_document['anchors']:
            if anchor['kind']=='hand':
                for local,i in enumerate(indices):
                    start_time,end_time=interval(anchor)
                    if start_time-1e-8<=t['timestamps_s'][i]<=end_time+1e-8:centroidal.friction[local]=max(1.,centroidal.friction[local])
    corrections={}
    if args.target_corrections:
        from motion_pipeline.support_target_correction import load_corrections
        correction_document=json.loads(args.target_corrections.read_text(encoding='utf-8'))
        assert correction_document['source_sha256']==r['source']['sha256']
        assert correction_document['trace_sha256']==sha(args.sampled_trace or parent/'trace.npz')
        corrections=load_corrections(args.target_corrections,t['timestamps_s'])
        assert set(corrections).issubset({task.frame_name for task in s.tasks2})
    targets=[]
    for i in indices:
        human={n:(t['human_positions_m'][i,j].copy(),t['human_quaternions_wxyz'][i,j].copy()) for j,n in enumerate(t['human_joint_names'].tolist())}
        s.update_targets(copy.deepcopy(human),offset_to_ground=False)
        current=[]
        for task in s.tasks2:
            target=task.transform_target_to_world.copy()
            if task.frame_name in corrections:
                target=mink.SE3.from_rotation_and_translation(target.rotation(),target.translation()+corrections[task.frame_name][i])
            current.append(target)
        targets.append(current)
    tasks=s.tasks2
    separation=MeshSeparation(model) if args.collisions else None
    tendon_coeff=[]
    for node in ET.parse(xml).getroot().findall('./tendon/fixed'):
        coeff=np.zeros(model.nv)
        for joint in node.findall('joint'):coeff[model.jnt_dofadr[model.joint(joint.get('joint')).id]]=float(joint.get('coef'))
        tendon_coeff.append(coeff)
    assert len(tendon_coeff)==model.ntendon,'Only fixed linear joint tendons supported in this experiment'
    def evaluate(x,jacobian):
        residual=[];blocks=[];constraint_rows=[];constraint_cols=[];constraint_values=[];bounds=[];min_clearance=np.inf;floor_violation=0.;min_self=np.inf;self_violation=0.;max_support=0.;max_tendon=0.
        def add(local,grad,bound):
            row=len(bounds);nz=np.where(np.abs(grad)>1e-12)[0];constraint_rows.extend([row]*len(nz));constraint_cols.extend((local*dimension+nz).tolist());constraint_values.extend(grad[nz].tolist());bounds.append(bound)
        for local,i in enumerate(indices):
            pose=coordinates.pose(local,x[local]);conf.update(pose);data=conf.data
            S=coordinates.velocity_map(local,x[local]) if jacobian else None
            block=[]
            for task,target in zip(tasks,targets[local]):
                task.set_target(target);error=task.compute_error(conf);residual.append(task.cost*error)
                if jacobian:block.append(task.cost[:,None]*(task.compute_jacobian(conf)@S))
            for body,point,target in contacts[local]:
                world=data.xpos[body]+data.xmat[body].reshape(3,3)@point
                residual.append(args.contact_cost*(world-target))
                if jacobian:
                    jp=np.zeros((3,model.nv));mujoco.mj_jac(model,data,jp,None,world,body)
                    block.append(args.contact_cost*(jp@S))
            if load_path:
                le,lj=load_path.evaluate(data,local,S,jacobian);residual.extend(le)
                if jacobian:block.extend(lj)
            if jacobian:blocks.append(sparse.csc_matrix(np.vstack(block)))
            for geom in plane.geoms:
                height,point=plane.lowest(data,geom)
                if jacobian or coordinates.policy=='fixed':
                    jp=np.zeros((3,model.nv));mujoco.mj_jac(model,data,jp,None,point,int(model.geom_bodyid[geom]))
                    grad=jp[2]@coordinates.velocity_map(local,x[local])
                    if np.linalg.norm(grad)<1e-10:continue
                min_clearance=min(min_clearance,height)
                floor_violation+=max(.002-height,0.)**2
                if jacobian and height<.08:
                    add(local,-grad,height-.002)
            for group in support_geoms[local]:
                height,point,geom=min(((*plane.lowest(data,g),g) for g in group),key=lambda item:item[0])
                max_support=max(max_support,height);excess=max(height-args.contact_height_max,0.);floor_violation+=excess**2
                if jacobian:
                    jp=np.zeros((3,model.nv));mujoco.mj_jac(model,data,jp,None,point,int(model.geom_bodyid[geom]));bound=args.contact_height_max-height
                    add(local,jp[2]@S,bound if bound>=0 else .5*bound)
            for k,coeff in enumerate(tendon_coeff):
                lo,hi=model.tendon_range[k];length=data.ten_length[k];violation=max(lo-length,length-hi,0.);max_tendon=max(max_tendon,violation);floor_violation+=violation**2
                if jacobian:
                    grad=coeff@S
                    # Fixed joint tendons are exactly linear: repair their full
                    # violation in the QP, unlike nonlinear contact restoration.
                    for g,bound in [(grad,hi-length),(-grad,length-lo)]:add(local,g,bound)
            if separation:
                cg,ch,minimum,violation,_=separation.query(data,np.arange(model.nv),jacobian)
                min_self=min(min_self,minimum);self_violation+=violation
                if jacobian:
                    for fullgrad,bound in zip(cg,ch):
                        grad=fullgrad@S
                        row=len(bounds);nz=np.where(np.abs(grad)>1e-12)[0]
                        constraint_rows.extend([row]*len(nz));constraint_cols.extend((local*dimension+nz).tolist());constraint_values.extend(grad[nz].tolist());bounds.append(bound)
        G=sparse.csc_matrix((constraint_values,(constraint_rows,constraint_cols)),shape=(len(bounds),len(indices)*dimension))
        meta={'min_variable_mesh_clearance_m':min_clearance,'geometry_violation_squared':floor_violation,'max_support_height_m':max_support,'max_coupled_tendon_violation':max_tendon}
        if args.contact_height_max:meta['support_height_limit_m']=args.contact_height_max
        if separation:meta.update(minimum_self_distance_m=min_self,collision_violation_squared=self_violation)
        if subgeometry:
            sg,sh,sm=subgeometry.evaluate(x,jacobian);G=sparse.vstack([G,sg],format='csc');bounds.extend(sh.tolist())
            for key in ['min_variable_mesh_clearance_m','minimum_self_distance_m']:meta[key]=min(meta.get(key,np.inf),sm[key])
            for key in ['geometry_violation_squared','collision_violation_squared']:meta[key]=meta.get(key,0.)+sm[key]
        if centroidal:
            cg,ch,cm=centroidal.evaluate(x,jacobian);G=sparse.vstack([G,cg],format='csc');bounds.extend(ch.tolist());meta.update(cm);meta['geometry_violation_squared']+=cm['centroidal_force_violation_squared']
        return np.concatenate(residual),sparse.block_diag(blocks,format='csc') if jacobian else None,G,np.array(bounds),meta
    initial=coordinates.initial.copy();settings=TemporalSettings(iterations=args.iterations,dt=float(np.median(np.diff(t['timestamps_s']))),trust_radius=args.trust_radius,qp_max_iter=args.qp_max_iter,qp_eps=args.qp_eps,geometry_tolerance_m=args.geometry_tolerance_m)
    if args.free_start:
        assert args.start==0 and args.end==len(q)-1
        settings.free_start=True
    if args.stationary_end:
        assert args.start==0 and args.end==len(q)-1
        settings.end_stationary=True
    if args.free_end:
        assert args.start==0 and args.end==len(q)-1 and not args.stationary_end
        settings.free_end=True
    if args.root_z:
        settings.velocity_budget=tuple([20.]+[9.]*len(selected))
        settings.acceleration_budget=tuple([1000.]+[150.]*len(selected))
        settings.reference_cost=tuple([100.]+[.01]*len(selected))
    if args.free_root:
        settings.velocity_budget=tuple([5.]*3+[9.]*3+[9.]*len(selected))
        settings.acceleration_budget=tuple([30.]*3+[150.]*3+[150.]*len(selected))
        settings.reference_cost=tuple([100.]*6+[.01]*len(selected))
    # Check a real task-Jacobian column against a numerical derivative before optimization.
    residual,J,_,_,_=evaluate(initial,True);check_local=min(133,len(indices)-3);check_col=check_local*dimension
    eps=1e-6;xp=initial.copy();xm=initial.copy();xp.ravel()[check_col]+=eps;xm.ravel()[check_col]-=eps
    derivative=(evaluate(xp,False)[0]-evaluate(xm,False)[0])/(2*eps)
    jac_error=float(np.max(np.abs(derivative-J[:,check_col].toarray().ravel())))
    assert jac_error<1e-4,('Jacobian check failed',jac_error)
    bounds=np.array([model.joint(names[j]).range for j in selected])
    centers=bounds.mean(axis=1);half=np.diff(bounds,axis=1).ravel()/2*args.soft_limit_factor;bounds=np.c_[centers-half,centers+half]
    if args.root_z:bounds=np.vstack([[0.,3.],bounds])
    if args.free_root:bounds=np.vstack([np.tile([-1000.,1000.],(3,1)),np.tile([-.6,.6],(3,1)),bounds])
    lower=np.broadcast_to(bounds[:,0],initial.shape).copy();upper=np.broadcast_to(bounds[:,1],initial.shape).copy()
    if args.free_root:lower[:,:3]=q[indices,:3]-.25;upper[:,:3]=q[indices,:3]+.25
    def progress(entry):print(json.dumps(entry),flush=True)
    def checkpoint(x,history):
        poses=q.copy()
        for local,i in enumerate(indices):poses[i]=coordinates.pose(local,x[local])
        temp=out/'checkpoint.partial'
        with temp.open('wb') as f:np.savez_compressed(f,qpos_wxyz=poses,source_frame_indices=t['source_frame_indices'],timestamps_s=t['timestamps_s'],selected_coordinates=x,iteration=np.array(history[-1]['iteration']),history_json=np.array(json.dumps(history)))
        temp.replace(out/'checkpoint.npz')
    corrected,history=solve_hinge_trajectory(initial,lower,upper,evaluate,settings,progress,checkpoint)
    result_q=q.copy()
    for local,i in enumerate(indices):result_q[i]=coordinates.pose(local,corrected[local])
    if not args.free_start:result_q[indices[:2]]=q[indices[:2]]
    if not args.stationary_end and not args.free_end:result_q[indices[-2:]]=q[indices[-2:]]
    assert np.array_equal(result_q[np.setdiff1d(np.arange(len(q)),indices)],q[np.setdiff1d(np.arange(len(q)),indices)])
    if not args.free_start:assert np.array_equal(corrected[:2],initial[:2])
    if not args.stationary_end and not args.free_end:assert np.array_equal(corrected[-2:],initial[-2:])
    def summary(poses):
        d=np.degrees(np.abs(np.diff(poses[:,7:],axis=0)));k,j=np.unravel_index(d.argmax(),d.shape)
        return {'max_joint_step_deg':float(d.max()),'peak_joint':names[j],'peak_source_pair':t['source_frame_indices'][k:k+2].tolist(),
            'right_shoulder_pitch_max_step_deg':float(d[:,names.index('right_shoulder_pitch_joint')].max()),
            'left_shoulder_pitch_max_step_deg':float(d[:,names.index('left_shoulder_pitch_joint')].max()),
            'selected_window_max_velocity_rad_s':float(np.abs(np.diff(poses[indices][:,np.array(selected)+7],axis=0)/settings.dt).max()),
            'selected_window_max_acceleration_rad_s2':float(np.abs(np.diff(poses[indices][:,np.array(selected)+7],n=2,axis=0)/settings.dt**2).max())}
    np.savez_compressed(out/'motion.npz',qpos_wxyz=result_q,source_frame_indices=t['source_frame_indices'],timestamps_s=t['timestamps_s'],joint_names=np.array(names))
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'status':'experimental_temporal_candidate_not_training_approval' if any(h['accepted'] for h in history) else 'optimization_failed_no_revision','question':f'Can training-model-aware constrained trajectory optimization improve complete {clip} without hiding physical limitations?',
        'code_sha256':sha(out/'producer.py'),'optimizer_sha256':sha(out/'optimizer.py'),'parent_run':str(parent.relative_to(ROOT)),
        'parent_report_sha256':sha(parent/'report.json'),'parent_trace_sha256':sha(parent/'trace.npz'),'input_hashes':{str(path.relative_to(ROOT)):sha(path) for path in [xml,parent/'mapping.json',parent/'trace.npz',parent/'report.json',Path(r['source_path'])]},'historical_input_hashes':r['input_hashes'],'historical_code_drift':historical_drift,
        'robot_model':str(xml.relative_to(ROOT)),'soft_limit_factor':args.soft_limit_factor,'coupled_tendon_count':len(tendon_coeff),'support_height_max_m':args.contact_height_max,
        'source_hashes':r.get('parent_input_hashes',r['input_hashes']),'gmr_commit':r['gmr_commit'],'time':dict(r['time'],target_fps=round(1/settings.dt),output_frames=len(q),last_source_index=float(t['source_frame_indices'][-1]),timestamp_span_s=float(t['timestamps_s'][-1]),stride=float(r['time']['source_fps'])*settings.dt,timing_status=timing_status),'conventions':r['conventions'],
        'clock_report':str(args.clock_report) if args.clock_report else None,'clock_report_sha256':sha(args.clock_report) if args.clock_report else None,
        'human_trace':str(args.sampled_trace) if args.sampled_trace else None,'human_trace_sha256':sha(args.sampled_trace) if args.sampled_trace else None,
        'target_corrections':{'path':str(args.target_corrections),'sha256':sha(args.target_corrections),'module_sha256':sha(ROOT/'motion_pipeline/support_target_correction.py')} if args.target_corrections else None,
        'hand_load_path':dict(load_path.record,module_sha256=sha(ROOT/'motion_pipeline/hand_load_path.py')) if load_path else None,
        'centroidal_force':{'module_sha256':sha(ROOT/'motion_pipeline/centroidal_force.py'),'flight_output_frames':np.where(centroidal.flight)[0].tolist(),'flight_policy':'Seed collision geometry over 25mm from plane for >=5 frames, shrink one frame at each boundary','mass_kg':centroidal.mass,'friction_per_frame':centroidal.friction.tolist(),'scope':'Necessary net-force cone and unforced flight; no moment or motor-force feasibility guarantee'} if centroidal else None,
        'settings':asdict(settings),'scope':args.scope,'selected_joint_names':[names[j] for j in selected],'window_output_frames':[args.start,args.end],
        'boundaries':('Initial poses optimized' if args.free_start else 'First two frames fixed')+('; final selected scalar-variable difference zero; inherited base angular motion may remain' if args.stationary_end else '; final poses optimized without rest constraint' if args.free_end else '; last two window frames fixed; outside poses unchanged'),'root_policy':'Actual root XYZ within +/-25cm of seed and local relative rotation-vector components +/-0.6rad' if args.free_root else 'Root height may change, xy and quaternion fixed' if args.root_z else 'All free-base coordinates fixed',
        'objective':'Original mapped stage2 residuals + recorded temporal/reference costs + optional recorded contact and arm-load-path residuals; explicit geometry/model/centroidal constraints',
        'seed_path':str(args.seed) if args.seed else None,'seed_sha256':sha(args.seed) if args.seed else None,
        'contact_targets':{'path':str(args.anchors),'sha256':sha(args.anchors),'cost':args.contact_cost,'status':'Kinematically inferred candidates, not force validated'} if args.anchors else None,
        'coordinate_module_sha256':sha(ROOT/'motion_pipeline/trajectory_coordinates.py'),
        'subframe_geometry':{'subdivisions':args.subframes,'refinement_report':str(args.subframe_refinement) if args.subframe_refinement else None,'refinement_report_sha256':sha(args.subframe_refinement) if args.subframe_refinement else None,'intervals':refinement,'module_sha256':sha(ROOT/'motion_pipeline/subframe_geometry.py')} if subgeometry else None,
        'self_collision_policy':'Selected model physical collision geoms plus rubber hand meshes; omit same weld, direct parent-child and explicit model exclusions; signed-distance margin 1mm' if separation else 'Not constrained',
        'jacobian_finite_difference_max_abs_error':jac_error,'baseline':summary(original_q),'seed_summary':summary(q),'candidate':summary(result_q),'iterations':history,
        'environment':{p:importlib.metadata.version(p) for p in ['numpy','scipy','mujoco','mink','osqp']},
        'runtime_module_hashes':{name:sha(out/('optimizer.py' if name=='temporal_ik.py' else name)) for name in ['temporal_ik.py','trajectory_coordinates.py','subframe_geometry.py','plane_geometry.py','mesh_separation.py','centroidal_force.py','hand_load_path.py','trajectory_rates.py']},
        'limitations':['Research hinge budgets and actual root-XYZ component budgets are recorded; relative rotation-offset derivatives are not actual root angular rates',
            'Inferred contact phases require review; proxy collision clearance does not certify dynamics','No source overwrite or automatic selection'],
        'output_sha256':sha(out/'motion.npz')}
    if args.source_support_flight_override:result['centroidal_force']['source_support_override']={'plan':str(args.anchors),'sha256':sha(args.anchors),'policy':'Source high-confidence air added; source-inferred hand/foot support suppresses geometry-only flight. Contact labels remain hypotheses.'}
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({'baseline':result['baseline'],'candidate':result['candidate']},indent=2),flush=True)


if __name__=='__main__':main()
