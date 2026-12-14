"""Whole-clip FK, target fidelity, mesh-ground and configured-contact audit.

An explicit parent may select another G1 motion. Geometry contacts are convex proxies, not a triangle
intersection or dynamic tracking certificate. No motion modifications.
"""
import argparse,copy,csv,hashlib,json,sys
from contextlib import redirect_stdout
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import mujoco,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.mesh_separation import MeshSeparation


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--parent',type=Path);p.add_argument('--robot-model',type=Path);p.add_argument('--anchors',type=Path);p.add_argument('--human-trace',type=Path);p.add_argument('--resampled',action='store_true');p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    parent=(args.parent or ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2').resolve()
    r=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    with np.load(parent/'trace.npz',allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    if args.human_trace:
        with np.load(args.human_trace,allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    with np.load(args.motion,allow_pickle=False) as z:q=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s']
    assert q.shape==(len(times),36) and np.isfinite(q).all()
    if args.resampled and not args.human_trace:
        assert np.allclose(indices,times*120) and times[0]>=t['timestamps_s'][0] and times[-1]<=t['timestamps_s'][-1]
        original_times=t['timestamps_s'].copy();hp=t['human_positions_m'];hq=t['human_quaternions_wxyz']
        t['human_positions_m']=np.stack([np.stack([np.interp(times,original_times,hp[:,j,k]) for k in range(3)],axis=1) for j in range(hp.shape[1])],axis=1)
        t['human_quaternions_wxyz']=np.stack([Slerp(original_times,Rotation.from_quat(hq[:,j],scalar_first=True))(times).as_quat(scalar_first=True) for j in range(hq.shape[1])],axis=1)
        t['qpos_wxyz']=q.copy()
    else:assert np.array_equal(indices,t['source_frame_indices']) and np.array_equal(times,t['timestamps_s'])
    assert np.max(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1))<1e-6
    xml=args.robot_model or ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml';params.ROBOT_XML_DICT['unitree_g1']=xml;params.IK_CONFIG_DICT['smplx']['unitree_g1']=parent/'mapping.json'
    with (out/'setup.log').open('w',encoding='utf-8') as f,redirect_stdout(f):
        s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=r['human_adapter']['height_proxy_m'],verbose=False)
    m=s.model;d=mujoco.MjData(m);mapping=json.loads((parent/'mapping.json').read_text(encoding='utf-8'));geoms=[];verts={}
    plane=PlaneGeometry(m);separation=MeshSeparation(m);minimum_proxy=np.inf;negative_proxy_frames=[];coupled_violations=[];physical_ground_min=np.inf
    anchor_document=json.loads(args.anchors.read_text(encoding='utf-8')) if args.anchors else {};anchors=anchor_document.get('anchors',[]);anchor_fps=float(anchor_document.get('fps',60))
    supports=[];support_groups=[plane.support_geoms(a['body'],a['kind']) for a in anchors]
    qvel=np.zeros((len(q),m.nv))
    for i in range(len(q)):
        lo=max(i-1,0);hi=min(i+1,len(q)-1);mujoco.mj_differentiatePos(m,qvel[i],float(times[hi]-times[lo]),q[lo],q[hi])
    for g in range(m.ngeom):
        if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:continue
        mesh=m.geom_dataid[g];a=m.mesh_vertadr[mesh];n=m.mesh_vertnum[mesh];geoms.append(g);verts[g]=m.mesh_vert[a:a+n].astype(float)
    rows=[];tracking=[];pairs={};fk=[]
    foot_bodies=['left_ankle_roll_link','right_ankle_roll_link'];hand_bodies=['left_rubber_hand','right_rubber_hand']
    for i,pose in enumerate(q):
        d.qpos[:]=pose;mujoco.mj_forward(m,d);fk.append(d.xpos.copy())
        _,_,distance,_,_=separation.query(d,np.arange(m.nv),False);minimum_proxy=min(minimum_proxy,distance)
        if distance<-.00001:negative_proxy_frames.append(i)
        if m.ntendon:
            cv=float(np.maximum(np.maximum(m.tendon_range[:,0]-d.ten_length,d.ten_length-m.tendon_range[:,1]),0).max());coupled_violations.append(cv)
        for g in plane.geoms:
            if m.geom_contype[g] or m.geom_conaffinity[g]:physical_ground_min=min(physical_ground_min,plane.lowest(d,g)[0])
        for k,(a,group) in enumerate(zip(anchors,support_groups)):
            if a.get('start_time_s',a['start_output_frame']/anchor_fps)-1e-8<=times[i]<=a.get('end_time_s',a['end_output_frame']/anchor_fps)+1e-8:
                height,point,geom=min(((*plane.lowest(d,g),g) for g in group),key=lambda v:v[0])
                jp=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,None,point,int(m.geom_bodyid[geom]));vel=jp@qvel[i]
                supports.append({'phase':k,'body':a['body'],'kind':a['kind'],'output_frame':i,'time_s':float(times[i]),'minimum_collision_height_m':height,'instantaneous_material_point_xy_speed_m_s':float(np.linalg.norm(vel[:2]))})
        h={n:(t['human_positions_m'][i,j].copy(),t['human_quaternions_wxyz'][i,j].copy()) for j,n in enumerate(t['human_joint_names'].tolist())}
        s.update_targets(copy.deepcopy(h),offset_to_ground=False)
        for body,e in mapping['ik_match_table2'].items():
            human,pw,rw,_,_=e;pos,quat=s.scaled_human_data[human];bid=m.body(body).id
            tracking.append({'output_frame':i,'source_frame':float(indices[i]),'time_s':float(times[i]),'body':body,
                'position_cost':pw,'orientation_cost':rw,'position_error_m':float(np.linalg.norm(d.xpos[bid]-pos)),
                'orientation_error_deg':float(np.degrees((Rotation.from_quat(quat,scalar_first=True).inv()*Rotation.from_matrix(d.xmat[bid].reshape(3,3))).magnitude()))})
        minimum={}
        for g in geoms:
            body=m.body(int(m.geom_bodyid[g])).name;z=float((verts[g]@d.geom_xmat[g].reshape(3,3)[2]).min()+d.geom_xpos[g,2]);minimum[body]=min(minimum.get(body,np.inf),z)
        contact_pairs=set();cross_pairs=set();floor_contacts=[]
        for contact in d.contact:
            g1,g2=map(int,contact.geom);b1,b2=map(int,m.geom_bodyid[[g1,g2]])
            if 0 in (b1,b2):
                floor_contacts.append(float(contact.dist));continue
            if contact.dist>=-.001:continue
            bnames=sorted([m.body(b1).name,m.body(b2).name]);key='|'.join(bnames)
            pair=pairs.setdefault(key,{'minimum_distance_m':0.,'frames':set(),'geom_pairs':set()})
            pair['minimum_distance_m']=min(pair['minimum_distance_m'],float(contact.dist));pair['frames'].add(i);pair['geom_pairs'].add(tuple(sorted([g1,g2])))
            contact_pairs.add(key)
            if (bnames[0].startswith('left_') and bnames[1].startswith('right_')) or (any('wrist' in n or 'rubber_hand' in n or 'elbow' in n for n in bnames) and any('torso' in n or 'pelvis' in n or 'hip' in n for n in bnames)):cross_pairs.add(key)
        rows.append({'output_frame':i,'source_frame':float(indices[i]),'time_s':float(times[i]),'root_z_m':float(pose[2]),'all_mesh_min_m':min(minimum.values()),
            **{n+'_min_m':minimum[n] for n in foot_bodies+hand_bodies},'configured_self_contact_pairs':len(contact_pairs),'cross_limb_or_arm_torso_pairs':len(cross_pairs),
            'configured_floor_min_contact_m':min(floor_contacts) if floor_contacts else None})
    for name,values in [('frames.csv',rows),('tracking.csv',tracking)]:
        with (out/name).open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    if supports:
        with (out/'support.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(supports[0]));w.writeheader();w.writerows(supports)
    np.savez_compressed(out/'fk.npz',robot_positions_m=np.stack(fk),robot_body_names=np.array([m.body(i).name or 'world' for i in range(m.nbody)]),robot_parents=m.body_parentid.copy())
    summaries={}
    for body in mapping['ik_match_table2']:
        values=[v for v in tracking if v['body']==body];pv=np.array([v['position_error_m'] for v in values]);rv=np.array([v['orientation_error_deg'] for v in values])
        summaries[body]={'position_mean_m':float(pv.mean()),'position_p95_m':float(np.percentile(pv,95)),'position_max_m':float(pv.max()),'orientation_mean_deg':float(rv.mean()),'orientation_p95_deg':float(np.percentile(rv,95))}
    dt=np.diff(times);v=np.diff(q[:,7:],axis=0)/dt[:,None];a=np.diff(v,axis=0)/((dt[:-1]+dt[1:])/2)[:,None]
    linear_v=np.diff(q[:,:3],axis=0)/dt[:,None];linear_a=np.diff(linear_v,axis=0)/((dt[:-1]+dt[1:])/2)[:,None]
    root_rot=Rotation.from_quat(q[:,3:7],scalar_first=True)
    local_w=(root_rot[:-1].inv()*root_rot[1:]).as_rotvec()/dt[:,None]
    world_w=root_rot[:-1].apply(local_w);world_alpha=np.diff(world_w,axis=0)/((dt[:-1]+dt[1:])/2)[:,None]
    jids=[m.joint(n).id for n in t['robot_joint_names'].tolist()];limits=m.jnt_range[jids]
    limit_violation=float(np.maximum(np.maximum(limits[:,0]-q[:,7:],q[:,7:]-limits[:,1]),0).max())
    pair_report={k:{'minimum_distance_m':v['minimum_distance_m'],'frame_count':len(v['frames']),'first_output_frame':min(v['frames']),'geom_pairs':sorted([list(p) for p in v['geom_pairs']])} for k,v in pairs.items()}
    support_summary={}
    for kind in ['foot','hand']:
        values=[v for v in supports if v['kind']==kind]
        if values:support_summary[kind]={'samples':len(values),'maximum_collision_surface_height_m':max(v['minimum_collision_height_m'] for v in values),'height_above_1cm_samples':sum(v['minimum_collision_height_m']>.01 for v in values),'tangent_speed_mean_m_s':float(np.mean([v['instantaneous_material_point_xy_speed_m_s'] for v in values])),'tangent_speed_p95_m_s':float(np.percentile([v['instantaneous_material_point_xy_speed_m_s'] for v in values],95)),'tangent_speed_max_m_s':max(v['instantaneous_material_point_xy_speed_m_s'] for v in values)}
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'status':'kinematic_audit_not_training_approval','motion_path':str(args.motion),'motion_sha256':sha(args.motion),'code_sha256':sha(__file__),'robot_model':str(xml),'robot_model_sha256':sha(xml),
        'sampling_fps':float(1/np.median(np.diff(times))),'human_target_interpretation':'Explicit time-grid SMPL-X FK trace' if args.human_trace else 'Interpolated saved FK targets, not a new SMPL-X FK evaluation' if args.resampled else 'Original saved SMPL-X FK',
        'human_trace':str(args.human_trace) if args.human_trace else None,'human_trace_sha256':sha(args.human_trace) if args.human_trace else None,
        'parent_run':str(parent.relative_to(ROOT)),'parent_report_sha256':sha(parent/'report.json'),'input_hashes':r['input_hashes'],'time':dict(r['time'],target_fps=round(1/float(np.median(np.diff(times)))),output_frames=len(q),last_source_index=float(indices[-1]),stride=float(np.median(np.diff(indices))),timestamp_span_s=float(times[-1])),'conventions':r['conventions'],
        'frames':len(q),'max_joint_step_deg':float(np.degrees(np.abs(np.diff(q[:,7:],axis=0))).max()),'max_joint_velocity_rad_s':float(np.abs(v).max()),'max_joint_acceleration_rad_s2':float(np.abs(a).max()),
        'joint_limit_violation_rad':limit_violation,'all_mesh_min_height_m':min(row['all_mesh_min_m'] for row in rows),
        'physical_collision_min_height_m':physical_ground_min,'minimum_physical_and_hand_proxy_distance_m':minimum_proxy,'negative_proxy_distance_frames':negative_proxy_frames,
        'coupled_tendon_violation_max':max(coupled_violations,default=0.),'coupled_tendon_violating_frames':sum(v>1e-6 for v in coupled_violations),'inferred_support':support_summary,
        'root_motion':{'max_translation_speed_m_s':float(np.linalg.norm(linear_v,axis=1).max()),'max_translation_acceleration_m_s2':float(np.linalg.norm(linear_a,axis=1).max()),
            'max_angular_speed_rad_s':float(np.linalg.norm(world_w,axis=1).max()),'max_angular_acceleration_rad_s2':float(np.linalg.norm(world_alpha,axis=1).max()),
            'final_translation_speed_m_s':float(np.linalg.norm(linear_v[-1])),'final_angular_speed_rad_s':float(np.linalg.norm(world_w[-1])),
            'conventions':'World-frame interval angular velocities from shortest SO(3) difference; accelerations from adjacent interval velocities'},
        'mesh_below_minus1mm_frames':sum(row['all_mesh_min_m']<-.001 for row in rows),
        'configured_floor_below_minus1mm_frames':sum(row['configured_floor_min_contact_m'] is not None and row['configured_floor_min_contact_m']<-.001 for row in rows),
        'configured_floor_min_contact_m':min((row['configured_floor_min_contact_m'] for row in rows if row['configured_floor_min_contact_m'] is not None),default=None),
        'configured_self_contact_frames':sum(row['configured_self_contact_pairs']>0 for row in rows),
        'cross_limb_or_arm_torso_contact_frames':sum(row['cross_limb_or_arm_torso_pairs']>0 for row in rows),
        'configured_contacts':pair_report,'tracking_table2':summaries,
        'body_ground_minima_m':{n:min(row[n+'_min_m'] for row in rows) for n in foot_bodies+hand_bodies},
        'root_change_from_reference_trace':{'z_max_m':float(np.abs(q[:,2]-t['qpos_wxyz'][:,2]).max()),'xy_max_m':float(np.abs(q[:,:2]-t['qpos_wxyz'][:,:2]).max()),'quaternion_max_abs':float(np.abs(q[:,3:7]-t['qpos_wxyz'][:,3:7]).max()),'trace':str(args.human_trace or parent/'trace.npz'),'note':'Explicit sampled trace may carry a warm-start robot trajectory, so this is not necessarily change from the paper baseline'},
        'limitations':['No contact force, support timing, foot sliding, continuous-time mesh or dynamic tracking approval',
            'Configured convex collision proxies may include assembly interference; pairs require review','No artifact was modified']}
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k in ['max_joint_step_deg','all_mesh_min_height_m','configured_self_contact_frames','cross_limb_or_arm_torso_contact_frames','body_ground_minima_m','root_change_from_reference_trace']},indent=2))
    print('hand tracking',json.dumps({k:v for k,v in summaries.items() if 'wrist' in k},indent=2))


if __name__=='__main__':main()
