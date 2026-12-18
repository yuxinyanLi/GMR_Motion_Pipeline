"""K1-only full-clip geometry/continuity extension; preserve the paper-style baseline.

Research budgets are not K1 hardware specifications. Contact masks are inferred
independently from each human clip and are hypotheses, not force measurements.
"""
import argparse, copy, hashlib, json, pickle, shutil, sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/GMR'))
import mink, mujoco, numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting, params
from motion_pipeline.temporal_ik import TemporalSettings, solve_hinge_trajectory
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.mesh_separation import MeshSeparation
from motion_pipeline.subframe_geometry import SubframeGeometry


def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def write(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf-8')


def adapt(item, args):
    parent = ROOT / item['output_dir']
    pr = json.loads((parent / 'report.json').read_text('utf-8'))
    for rel, digest in json.loads((parent / 'integrity.json').read_text('utf-8')).items():
        assert sha(parent / rel) == digest, rel
    with np.load(parent / 'trace.npz', allow_pickle=False) as z: trace = {k:z[k].copy() for k in z.files}
    with np.load(parent / 'robot_motion.npz', allow_pickle=False) as z:
        q = z['qpos_wxyz'].copy(); names = z['joint_names'].tolist()
    if args.seed:
        with np.load(args.seed, allow_pickle=False) as z:
            assert np.array_equal(z['timestamps_s'], trace['timestamps_s'])
            assert np.array_equal(z['source_frame_indices'], trace['source_frame_indices'])
            q=z['qpos_wxyz'].astype(float).copy()
    times = trace['timestamps_s']; n = len(q); clip = item['motion_id'].split(':')[1]
    out = parent.parent / args.batch_id
    out.mkdir(parents=True, exist_ok=False)
    for file in [Path(__file__), ROOT / 'motion_pipeline/temporal_ik.py',
                 ROOT / 'motion_pipeline/trajectory_coordinates.py', ROOT / 'motion_pipeline/mesh_separation.py',
                 ROOT / 'motion_pipeline/plane_geometry.py']:
        shutil.copyfile(file, out / ('producer.py' if file == Path(__file__) else file.name))
    shutil.copyfile(parent / 'mapping.json', out / 'mapping.json')
    xml = ROOT / 'third_party/GMR/assets/booster_k1/K1_serial.xml'
    params.ROBOT_XML_DICT['booster_k1'] = xml
    params.IK_CONFIG_DICT['smplx']['booster_k1'] = parent / 'mapping.json'
    with (out / 'setup.log').open('w') as f, redirect_stdout(f):
        solver = GeneralMotionRetargeting('smplx', 'booster_k1',
            actual_human_height=pr['human_adapter']['height_proxy_m'], verbose=False)
    m = solver.model; conf = mink.Configuration(m); plane = PlaneGeometry(m)
    sep = MeshSeparation(m, margin=.001)
    coords = TrajectoryCoordinates(m, q, list(range(22)), 'free' if args.free_root else 'z')
    initial = coords.initial.copy(); d = coords.dimension
    subgeometry=SubframeGeometry(m,coords,args.subframes) if args.subframes>1 else None
    dense_data=mujoco.MjData(m)

    def soft_dense(x,jacobian):
        residual=[];rr=[];cc=[];vv=[];minimum=np.inf;minself=np.inf;fv=0.;sv=0.
        jp=np.zeros((3,m.nv));weight=args.geometry_weight
        def append(i,A,B,fullgrad,value):
            row=len(residual);residual.append(weight*value)
            if jacobian:
                for endpoint,T in [(i,A),(i+1,B)]:
                    grad=weight*fullgrad@T;nz=np.flatnonzero(abs(grad)>1e-12)
                    rr.extend([row]*len(nz));cc.extend((endpoint*d+nz).tolist());vv.extend(grad[nz].tolist())
        for i in range(n-1):
            for k in range(1,args.subframes):
                pose,A,B=coords.interpolate(i,k/args.subframes,x,jacobian)
                dense_data.qpos[:]=pose;mujoco.mj_forward(m,dense_data)
                for g in plane.geoms:
                    height,point=plane.lowest(dense_data,g);minimum=min(minimum,height);fv+=max(.002-height,0.)**2
                    if height<.002:
                        if jacobian:mujoco.mj_jac(m,dense_data,jp,None,point,int(m.geom_bodyid[g]))
                        append(i,A,B,-jp[2],.002-height)
                grads,h,ms,violation,_=sep.query(dense_data,np.arange(m.nv),True)
                minself=min(minself,ms);sv+=violation
                for grad,bound in zip(grads,h):
                    if bound<0:append(i,A,B,grad,-2*bound)
        J=sparse.csc_matrix((vv,(rr,cc)),shape=(len(residual),n*d)) if jacobian else None
        return np.array(residual),J,dict(min_variable_mesh_clearance_m=minimum,
            minimum_self_distance_m=minself,geometry_violation_squared=fv,collision_violation_squared=sv)
    targets = []
    hn = trace['human_joint_names'].tolist()
    for i in range(n):
        human = {name:(trace['human_positions_m'][i,j].copy(), trace['human_quaternions_wxyz'][i,j].copy()) for j,name in enumerate(hn)}
        solver.update_targets(copy.deepcopy(human), offset_to_ground=False)
        targets.append([t.transform_target_to_world.copy() for t in solver.tasks2])
    # Source-specific low/slow support hypotheses, each independently computed.
    sources = ['left_foot', 'right_foot', 'left_wrist', 'right_wrist']
    bodies = ['left_foot_link', 'right_foot_link', 'left_hand_link', 'right_hand_link']
    human = trace['human_positions_m'][:, [hn.index(s) for s in sources]].astype(float)
    floor = float(np.percentile(human[:,:,2].min(axis=1), 2))
    speed = np.linalg.norm(np.gradient(human, .02, axis=0), axis=2)
    masks = (human[:,:,2] < floor + .04) & (speed < 1.2)
    for j in range(4):
        for group in np.split(np.where(masks[:,j])[0], np.where(np.diff(np.where(masks[:,j])[0]) != 1)[0]+1):
            if len(group) < 3: masks[group,j] = False
    groups = [[g for g in plane.geoms if m.geom_bodyid[g] == m.body(body).id and
               (m.geom_contype[g] or m.geom_conaffinity[g])] for body in bodies]
    support = [[groups[j] for j in range(4) if masks[i,j]] for i in range(n)]
    write(out / 'support_hypotheses.json', dict(source_floor_proxy_m=floor,
        height_band_m=.04, speed_limit_m_s=1.2, minimum_run_samples=3,
        source_joints=sources, robot_bodies=bodies, candidate_frames=[np.where(masks[:,j])[0].tolist() for j in range(4)],
        status='Independent human low/slow hypotheses, not measured contacts',
        source_trace_sha256=sha(parent/'trace.npz')))
    # Read-only constant-height counterfactual, before allowing trajectory changes.
    need = -np.inf; allowed = np.inf
    for i, pose in enumerate(q):
        conf.update(pose)
        need = max(need, .002-min(plane.lowest(conf.data,g)[0] for g in plane.geoms))
        for group in support[i]: allowed = min(allowed, .012-min(plane.lowest(conf.data,g)[0] for g in group))
    write(out / 'constant_height_counterfactual.json', dict(minimum_shift_no_penetration_m=need,
        maximum_shift_candidate_support_m=allowed, intersection_nonempty=bool(need<=allowed),
        conditional_on='above source-specific support hypotheses; not measured contacts'))

    def evaluate(x, jacobian):
        residual=[]; blocks=[]; rr=[]; cc=[]; vv=[]; bounds=[]
        minimum=np.inf; minself=np.inf; floor_violation=0.; collision_violation=0.; maxsupport=0.
        def add(i, grad, bound):
            nz=np.flatnonzero(abs(grad)>1e-12); row=len(bounds)
            rr.extend([row]*len(nz));cc.extend((i*d+nz).tolist());vv.extend(grad[nz].tolist());bounds.append(bound)
        jp=np.zeros((3,m.nv))
        for i in range(n):
            conf.update(coords.pose(i,x[i]));data=conf.data
            S=coords.velocity_map(i,x[i]) if jacobian else None
            block=[]
            for task,target in zip(solver.tasks2, targets[i]):
                task.set_target(target);residual.append(task.cost*task.compute_error(conf))
                if jacobian:block.append(task.cost[:,None]*(task.compute_jacobian(conf)@S))
            for group in support[i]:
                height,point=min((plane.lowest(data,g) for g in group),key=lambda p:p[0])
                g=min(group,key=lambda g:plane.lowest(data,g)[0]);maxsupport=max(maxsupport,height)
                residual.append(np.array([60.*(height-.004)]))
                if jacobian:
                    mujoco.mj_jac(m,data,jp,None,point,int(m.geom_bodyid[g]));block.append(60.*(jp[2]@S)[None,:])
            for g in plane.geoms:
                height,point=plane.lowest(data,g);minimum=min(minimum,height)
                floor_violation+=max(.002-height,0.)**2
                if jacobian and height<.10:
                    mujoco.mj_jac(m,data,jp,None,point,int(m.geom_bodyid[g]));grad=jp[2]@S
                    if not args.soft_geometry:add(i,-grad,height-.002)
                if args.soft_geometry and height<.002:
                    residual.append(np.array([args.geometry_weight*(.002-height)]))
                    if jacobian:block.append((-args.geometry_weight*grad)[None,:])
            gradients,h,ms,violation,_=sep.query(data,np.arange(m.nv),jacobian)
            minself=min(minself,ms);collision_violation+=violation
            if jacobian:
                for grad,bound in zip(gradients,h):
                    if not args.soft_geometry:add(i,grad@S,bound)
                    elif bound<0:block.append((args.geometry_weight*grad@S)[None,:])
            if args.soft_geometry:
                # query() emits half of a negative gap for hard restoration rows.
                # Recover the full violation for an explicit soft hinge penalty.
                if not jacobian:
                    _,soft_h,_,_,_=sep.query(data,np.arange(m.nv),True)
                else:soft_h=h
                residual.extend([np.array([-2*args.geometry_weight*b]) for b in soft_h if b<0])
            if jacobian:blocks.append(sparse.csc_matrix(np.vstack(block)))
        G=sparse.csc_matrix((vv,(rr,cc)),shape=(len(bounds),n*d))
        meta=dict(
            min_variable_mesh_clearance_m=minimum, geometry_violation_squared=floor_violation,
            minimum_self_distance_m=minself, collision_violation_squared=collision_violation,
            inferred_support_height_max_m=maxsupport)
        if subgeometry:
            if args.soft_geometry:
                sr,sj,sm=soft_dense(x,jacobian);residual.append(sr)
                assembled=sparse.block_diag(blocks,format='csc') if jacobian else None
                if jacobian:assembled=sparse.vstack([assembled,sj],format='csc')
            else:
                sg,sh,sm=subgeometry.evaluate(x,jacobian)
                G=sparse.vstack([G,sg],format='csc');bounds.extend(sh.tolist())
            for key in ['min_variable_mesh_clearance_m','minimum_self_distance_m']:meta[key]=min(meta[key],sm[key])
            for key in ['geometry_violation_squared','collision_violation_squared']:meta[key]+=sm[key]
        if not(subgeometry and args.soft_geometry):assembled=sparse.block_diag(blocks,format='csc') if jacobian else None
        return np.concatenate(residual), assembled, G, np.array(bounds), meta

    prefix=6 if args.free_root else 1
    settings=TemporalSettings(dt=.02,velocity_budget=tuple(([3.]*3+[6.]*3 if args.free_root else [3.])+[8.]*22),
        acceleration_budget=tuple(([50.]*3+[200.]*3 if args.free_root else [50.])+[200.]*22),reference_cost=tuple([100.]*prefix+[.05]*22),
        velocity_cost=.005,acceleration_cost=2e-5,trust_radius=.2,iterations=args.iterations,
        free_start=True,free_end=True,qp_max_iter=30000,qp_eps=1e-5,
        geometry_tolerance_m=1e-5,qp_objective_scale=.001)
    bounds=np.vstack([np.tile([-1000.,1000.],(3,1)),np.tile([-.35,.35],(3,1)),m.jnt_range[1:]]) if args.free_root else np.vstack([[q[:,2].min()-.3,q[:,2].max()+.3],m.jnt_range[1:]])
    lo=np.broadcast_to(bounds[:,0],initial.shape).copy();hi=np.broadcast_to(bounds[:,1],initial.shape).copy()
    if args.free_root:lo[:,:3]=q[:,:3]-.3;hi[:,:3]=q[:,:3]+.3
    else:lo[:,0]=q[:,2]-.3;hi[:,0]=q[:,2]+.3
    # Gate the smooth mapped-task Jacobian separately from nonsmooth collision queries.
    # Signed-distance derivatives have independent K1 penetration controls in the log.
    k=n//2;eps=1e-6;error=0.
    for column in [0, coords.prefix, coords.prefix+2, coords.prefix+8]:
        conf.update(coords.pose(k,initial[k]));S=coords.velocity_map(k,initial[k])
        analytic=[]
        for task,target in zip(solver.tasks2,targets[k]):
            task.set_target(target);analytic.append(task.cost*(task.compute_jacobian(conf)@S)[:,column])
        values=[]
        for sign in [1,-1]:
            trial=initial[k].copy();trial[column]+=sign*eps;conf.update(coords.pose(k,trial))
            values.append(np.concatenate([task.cost*task.compute_error(conf) for task in solver.tasks2]))
        error=max(error,float(abs((values[0]-values[1])/(2*eps)-np.concatenate(analytic)).max()))
    assert error<1e-4, ('mapped task Jacobian',error)
    write(out/'settings.json',dict(settings=asdict(settings),task_jacobian_error=error,
        root_policy='Free root within +/-30cm and relative rotation components +/-0.35rad' if args.free_root else 'Root XY/orientation fixed; Z +/-30cm; all K1 hinges',
        budgets='Research time budgets, not verified K1 motor specifications',
        support_cost=60.,support_target_height_m=.004,self_margin_m=.001,floor_margin_m=.002,
        soft_geometry=args.soft_geometry,geometry_weight=args.geometry_weight,subframes=args.subframes,
        seed=str(args.seed) if args.seed else None))
    def checkpoint(x,history):
        poses=np.array([coords.pose(i,x[i]) for i in range(n)])
        with (out/'checkpoint.partial').open('wb') as f:
            np.savez_compressed(f,qpos_wxyz=poses,timestamps_s=times,source_frame_indices=trace['source_frame_indices'])
        (out/'checkpoint.partial').replace(out/'checkpoint.npz')
        write(out/'optimization.json',history)
    result,history=solve_hinge_trajectory(initial,lo,hi,evaluate,settings,
        progress=lambda h:print(clip,json.dumps(h),flush=True),checkpoint=checkpoint)
    poses=np.array([coords.pose(i,result[i]) for i in range(n)])
    trace['qpos_wxyz']=poses
    np.savez_compressed(out/'trace.npz',**trace)
    np.savez_compressed(out/'robot_motion.npz',qpos_wxyz=poses,timestamps_s=times,
        source_frame_indices=trace['source_frame_indices'],joint_names=np.array(names),fps=np.array([50.]))
    with (out/'robot_motion.pkl').open('wb') as f:
        pickle.dump(dict(fps=50.,root_pos=poses[:,:3],root_rot=poses[:,[4,5,6,3]],dof_pos=poses[:,7:],local_body_pos=None,link_body_list=None),f)
    refdir=out/'reference';refdir.mkdir();reference=refdir/f'cmu{clip}_K1_50fps.npz'
    rot=Rotation.from_quat(poses[:,3:7],scalar_first=True);w=(rot[1:]*rot[:-1].inv()).as_rotvec()/.02
    w=np.vstack([w[0],(w[:-1]+w[1:])/2,w[-1]])
    np.savez_compressed(reference,fps=np.array([50.]),joint_names=np.array(names),
        joint_pos=poses[:,7:].astype(np.float32),joint_vel=np.gradient(poses[:,7:],.02,axis=0).astype(np.float32),
        root_pos_w=poses[:,:3].astype(np.float32),root_quat_w=poses[:,3:7].astype(np.float32),
        root_lin_vel_w=np.gradient(poses[:,:3],.02,axis=0).astype(np.float32),root_ang_vel_w=w.astype(np.float32))
    write(out/'optimization.json',history)
    inputs=[parent/'trace.npz',parent/'robot_motion.npz',parent/'report.json',parent/'mapping.json',
        xml,Path(__file__),ROOT/'motion_pipeline/temporal_ik.py',ROOT/'motion_pipeline/trajectory_coordinates.py',
        ROOT/'motion_pipeline/mesh_separation.py',ROOT/'motion_pipeline/plane_geometry.py']
    inputs.append(ROOT/'motion_pipeline/subframe_geometry.py')
    shutil.copyfile(ROOT/'motion_pipeline/subframe_geometry.py',out/'subframe_geometry.py')
    if args.seed:inputs.append(args.seed.resolve())
    write(out/'report.json',dict(method='Independent K1 full-clip constrained trajectory extension, not paper baseline',
        parent=item['output_dir'],robot='booster_k1',motion_id=item['motion_id'],training_eligible=False,
        human_adapter=pr['human_adapter'],parameters=asdict(settings),conventions=pr['conventions'],
        input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        source_provenance=pr,frames_preserved=bool(len(poses)==len(q)),
        timestamps_preserved=True,root_xy_and_quaternions_unchanged=bool(np.array_equal(poses[:,:2],q[:,:2]) and np.array_equal(poses[:,3:7],q[:,3:7])),
        accepted_updates=sum(bool(h['accepted']) for h in history),
        limitations=['No K1 dynamics, controller or training validation',
        'Saved-frame constraints; 200Hz independent audit still required',
        'Support masks independently inferred, not measured; no horizontal slip constraint',
        'Root XY/orientation fixed; research budgets may limit feasible repair']))
    write(out/'integrity.json',{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    return dict(motion_id=item['motion_id'],output_dir=out.relative_to(ROOT).as_posix(),reference=reference.relative_to(ROOT).as_posix(),
        sha256=sha(reference),frames=n,training_eligible=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-id',required=True);parser.add_argument('--clip',choices=['90_19','85_14'],required=True)
    parser.add_argument('--iterations',type=int,default=18)
    parser.add_argument('--soft-geometry',action='store_true',help='Feasibility restoration candidate, not a geometry pass')
    parser.add_argument('--geometry-weight',type=float,default=1000.)
    parser.add_argument('--seed',type=Path)
    parser.add_argument('--free-root',action='store_true')
    parser.add_argument('--subframes',type=int,default=1)
    args=parser.parse_args()
    if not args.batch_id.startswith('run_') or Path(args.batch_id).name!=args.batch_id:raise ValueError('Fresh run_* name required')
    index=json.loads((ROOT/'data/indexes/retargeting/run_20261217_k1_pair_baseline_v1/manifest.json').read_text('utf-8'))
    item=next(i for i in index['references'] if i['motion_id']=='cmu:'+args.clip)
    result=adapt(item,args)
    directory=ROOT/'data/indexes/retargeting'/args.batch_id
    directory.mkdir(parents=True,exist_ok=False);write(directory/'manifest.json',dict(robot='booster_k1',references=[result],training_started=False))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
