"""Local-only conversion with the pinned training repository's pure loader code.

Extracts only reviewed math functions, converter MotionLoader, and reference
MotionLoader from pinned source snapshots. Does not import mjlab, call converter
main, access W&B, render, install dependencies, contact the server or train.
"""
import argparse,ast,glob,hashlib,json,math,os,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import mujoco,numpy as np,torch


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def selected_source(path,names,namespace):
    tree=ast.parse(path.read_text(encoding='utf-8'));nodes=[]
    for node in tree.body:
        if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in names:
            if isinstance(node,ast.FunctionDef):node.decorator_list=[]
            nodes.append(node)
        elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):nodes.append(node)
    assert len(nodes)==len(names),(path,names)
    module=ast.Module(body=ast.parse('from __future__ import annotations').body+nodes,type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),str(path),'exec'),namespace)
    return namespace


def preserve_same_grid_poses(motion,q):
    """50Hz->50Hz is identity; retain pinned velocity math on exact copied poses."""
    motion.motion_base_poss=torch.as_tensor(q[:,:3].copy(),dtype=torch.float32,device=motion.device)
    motion.motion_base_rots=torch.as_tensor(q[:,3:7].copy(),dtype=torch.float32,device=motion.device)
    motion.motion_dof_poss=torch.as_tensor(q[:,7:].copy(),dtype=torch.float32,device=motion.device)
    motion._compute_velocities()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--clip-id',default='cmu90_19');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not re.fullmatch(r'cmu\d+_\d+(?:_s\d{2})?',args.clip_id):raise ValueError('Use an explicit CMU clip ID, optionally with a source-segment suffix _sNN')
    args.output.mkdir(parents=True,exist_ok=False)
    contract=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1';upstream=contract/'upstream'
    manifests=[json.loads((contract/'upstream_manifest.json').read_text(encoding='utf-8'))['files'],json.loads((contract/'additional_sources.json').read_text(encoding='utf-8'))]
    for records in manifests:
        for r in records:
            name=r.get('snapshot') or ('mjlab_g1_env_cfgs.py' if r['path'].endswith('/config/g1/env_cfgs.py') else Path(r['path']).name)
            blob=(upstream/name).read_bytes();gitsha=hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest();assert gitsha==r['blob_sha'],name
    with np.load(args.motion,allow_pickle=False) as z:q=z['qpos_wxyz'];times=z['timestamps_s'];names=z['joint_names'].tolist()
    input_fps=round(1/float(np.median(np.diff(times))))
    assert input_fps in (50,60,120) and len(q)>2 and np.isfinite(q).all() and np.allclose(np.diff(times),1/input_fps)
    model=mujoco.MjModel.from_xml_path(str(contract/'training_g1_diagnostic.xml'))
    assert names==[model.joint(i).name for i in range(1,model.njnt)]
    tree=ast.parse((upstream/'csv_to_npz.py').read_text(encoding='utf-8'))
    main_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    calls=[n for n in ast.walk(main_node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='MotionLoader']
    converter_names=ast.literal_eval(next(k.value for k in calls[0].keywords if k.arg=='joint_names'));assert converter_names==names
    csv_path=args.output/f'{args.clip_id}_G1_{input_fps}fps_xyzw.csv';np.savetxt(csv_path,np.c_[q[:,:3],q[:,[4,5,6,3]],q[:,7:]],delimiter=',',fmt='%.17g')
    assert np.array_equal(np.loadtxt(csv_path,delimiter=','),np.c_[q[:,:3],q[:,[4,5,6,3]],q[:,7:]])
    ns={'torch':torch,'np':np,'math':math};selected_source(upstream/'math.py',{'quat_slerp','quat_mul','quat_conjugate','axis_angle_from_quat'},ns)
    selected_source(upstream/'csv_to_npz.py',{'MotionLoader'},ns);torch.set_num_threads(2)
    motion=ns['MotionLoader'](str(csv_path),names,float(input_fps),50.,'cpu')
    if input_fps==50:preserve_same_grid_poses(motion,q)
    fields={'joint_pos':'motion_dof_poss','joint_vel':'motion_dof_vels','root_pos_w':'motion_base_poss','root_quat_w':'motion_base_rots','root_lin_vel_w':'motion_base_lin_vels','root_ang_vel_w':'motion_base_ang_vels'}
    arrays={key:getattr(motion,attr).cpu().numpy() for key,attr in fields.items()};arrays.update(fps=np.array([50.]),joint_names=np.array(names))
    if input_fps==50:
        assert np.array_equal(np.c_[arrays['root_pos_w'],arrays['root_quat_w'],arrays['joint_pos']],q.astype(np.float32))
    count=math.floor((len(q)-1)*50/input_fps+1e-6)+1
    assert arrays['joint_pos'].shape==(count,29)
    assert all(np.isfinite(arrays[key]).all() for key in fields)
    assert np.max(np.abs(np.linalg.norm(arrays['root_quat_w'],axis=1)-1))<1e-6
    result_path=args.output/f'{args.clip_id}_G1_50fps.npz';np.savez_compressed(result_path,**arrays)
    # Execute the actual pinned reference loader's constructor. FK is checked in
    # the separate model audit; only its name contract is needed to load tensors.
    namespace={'torch':torch,'np':np,'os':os,'glob':glob,'json':json}
    selected_source(upstream/'motion_commands.py',{'MOTION_FIELDS','resolve_motion_file','load_clip','MotionLoader'},namespace)
    class FKSignature:
        joint_names=names
    loaded=namespace['MotionLoader'](str(result_path),FKSignature(),device='cpu')
    assert loaded.fps==50. and loaded.time_step_total==count and loaded.motion_ends.tolist()==[count]
    for key in fields:assert np.array_equal(getattr(loaded,key).numpy(),arrays[key])
    qp=np.c_[arrays['root_pos_w'],arrays['root_quat_w'],arrays['joint_pos']]
    np.savez_compressed(args.output/'reference_qpos_50fps.npz',qpos_wxyz=qp,timestamps_s=np.arange(count)/50,source_frame_indices=np.arange(count)/50*120,joint_names=np.array(names))
    report={'status':'format_verified_quality_pending','training_eligible':False,'clip_id':args.clip_id,'code_sha256':sha(__file__),'source_motion':str(args.motion),'source_motion_sha256':sha(args.motion),'training_model_sha256':sha(contract/'training_g1_diagnostic.xml'),
        'supermimic_commit':'b0d8b640eaa4a5ee0c8301dbccb8d113d6a38508','mjlab_commit':'379c55e88b1dec73f93943e524a879b2ebbf45c5','converter_sha256':sha(upstream/'csv_to_npz.py'),'reference_loader_sha256':sha(upstream/'motion_commands.py'),
        'schema':list(arrays),'joint_names':names,'csv_quaternion':'xyzw','npz_quaternion':'wxyz','velocities':'Root linear/angular world frame; joints radians/second; exact pinned converter differences',
        'input_fps':input_fps,'input_frames':len(q),'input_span_s':float(times[-1]),'output_fps':50.,'output_frames':count,'output_span_s':(count-1)/50,
        'offline_math_decorators_removed':True,
        'sampling':'Entire input interval on the output grid, matching pinned converter floor(duration/dt)+1; no action segment cropped',
        'same_grid_pose_identity_copy':input_fps==50,'same_grid_note':'For50->50 copy optimized poses directly tofloat32 and call exact pinned velocity methods; bypass frame-blend rounding plus near-identical-quaternion previous-sample fallback. Upstream source files unchanged.',
        'actual_reference_loader_constructor_passed':True,'fk_scope':'Separate training-model FK/geometry audit, not an installed full training environment','no_training_or_upload':True,
        'file_hashes':{path.name:sha(path) for path in args.output.iterdir() if path.is_file()}}
    (args.output/'conversion.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({'frames':count,'schema':list(arrays),'loader_passed':True,'training_eligible':False},indent=2))


if __name__=='__main__':main()
