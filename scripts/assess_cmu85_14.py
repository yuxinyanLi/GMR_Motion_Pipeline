"""Read-only assessment of existing CMU 85_14 G1 reference-motion data.

No new IK, trimming, filtering, visualization, training or acceptance of labels.
Contact geometry checks describe this model, not a real-robot validation.
"""
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    out=ROOT/'evaluation/diagnostics/cmu85_14_readiness_v1';out.mkdir(exist_ok=False)
    folder=ROOT/'projects/06_multiple_backflips/outputs/unitree_g1/cmu_85_14/run_20261212_projects_v1'
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    hashes=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
    assert all(sha(folder/k)==v for k,v in hashes.items())
    source=Path(report['source_path']);assert sha(source)==report['source']['sha256']
    input_status={k:sha(ROOT/k)==v for k,v in report['input_hashes'].items()}
    xml=ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'
    assert input_status[str(xml.relative_to(ROOT))]
    with np.load(folder/'trace.npz',allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    q=t['qpos_wxyz'];times=t['timestamps_s'];indices=t['source_frame_indices'];names=t['robot_joint_names'].tolist()
    with np.load(folder/'robot_motion.npz',allow_pickle=False) as z:
        assert np.array_equal(q,z['qpos_wxyz']) and np.array_equal(times,z['timestamps_s'])
        assert z['joint_names'].tolist()==names and float(z['fps'])==60
    # Our own hash-verified output pickle only, not downloaded object metadata.
    with (folder/'robot_motion.pkl').open('rb') as f:legacy=pickle.load(f)
    assert np.array_equal(q[:,:3],legacy['root_pos']) and np.array_equal(q[:,[4,5,6,3]],legacy['root_rot']) and np.array_equal(q[:,7:],legacy['dof_pos'])
    with np.load(source,allow_pickle=False) as z:
        source_pose=z['poses'];source_body=z['pose_body'];source_root=z['root_orient'];source_trans=z['trans'];fps=float(z['mocap_frame_rate'])
        finite_source=all(np.isfinite(z[k]).all() for k in ('poses','betas','trans','root_orient','pose_body'))
    assert finite_source and np.array_equal(source_pose[:,3:66],source_body) and np.array_equal(source_pose[:,:3],source_root)
    assert np.array_equal(indices,np.arange(0,len(source_pose),2)) and np.allclose(times,indices/fps,atol=1e-12,rtol=0)
    assert np.allclose(np.diff(times),1/60,atol=1e-12,rtol=0) and np.isfinite(q).all()
    model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model)
    jid=[i for i in range(model.njnt) if model.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE]
    assert [model.joint(i).name for i in jid]==names
    limited=model.jnt_limited[jid].astype(bool);bounds=model.jnt_range[jid]
    violations=np.maximum(np.maximum(bounds[:,0]-q[:,7:],q[:,7:]-bounds[:,1])[:,limited],0)
    step=np.degrees(np.abs(np.diff(q[:,7:],axis=0)));k,j=np.unravel_index(step.argmax(),step.shape)
    after_k,after_j=np.unravel_index(step[3:].argmax(),step[3:].shape);after_k+=3
    rstep=np.linalg.norm(np.diff(q[:,:3],axis=0),axis=1)
    root_rot=Rotation.from_quat(q[:,3:7],scalar_first=True)
    root_angle=np.degrees((root_rot[:-1].inv()*root_rot[1:]).magnitude())
    dt=np.diff(times);velocity=np.diff(q[:,7:],axis=0)/dt[:,None]
    plane=model.geom('floor').id
    geoms=[int(g) for side in ('left','right') for g in np.where(model.geom_bodyid==model.body(side+'_ankle_roll_link').id)[0] if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
    assert len(geoms)==2
    mesh_geoms=np.where(model.geom_type==mujoco.mjtGeom.mjGEOM_MESH)[0].tolist()
    vertices={g:model.mesh_vert[int(model.mesh_vertadr[model.geom_dataid[g]]):int(model.mesh_vertadr[model.geom_dataid[g]])+int(model.mesh_vertnum[model.geom_dataid[g]])].astype(float) for g in mesh_geoms}
    def height(g,normal,origin):
        direction=data.geom_xmat[g].reshape(3,3).T@normal
        return float((vertices[g]@direction).min()+(data.geom_xpos[g]-origin)@normal)
    distances=[];fkerror=0.;rows=[];contacts={};contact_frames=0
    for i,pose in enumerate(q):
        data.qpos[:]=pose;mujoco.mj_forward(model,data)
        fkerror=max(fkerror,float(np.max(np.abs(data.xpos-t['robot_positions_m'][i]))))
        normal=data.geom_xmat[plane].reshape(3,3)[:,2];origin=data.geom_xpos[plane]
        d=[height(g,normal,origin) for g in geoms];distances.append(d)
        allheights=[height(g,normal,origin) for g in mesh_geoms]
        worst=int(np.argmin(allheights));has_self=False
        for contact in data.contact:
            a,b=map(int,contact.geom)
            if contact.dist>=-.001 or 0 in (int(model.geom_bodyid[a]),int(model.geom_bodyid[b])):continue
            pair=tuple(sorted([model.body(int(model.geom_bodyid[a])).name,model.body(int(model.geom_bodyid[b])).name]))
            entry=contacts.setdefault('|'.join(pair),{'contact_occurrences':0,'minimum_contact_distance_m':0.,'first_output_frame':i})
            entry['contact_occurrences']+=1;entry['minimum_contact_distance_m']=min(entry['minimum_contact_distance_m'],float(contact.dist));has_self=True
        contact_frames+=has_self
        rows.append({'output_frame':i,'source_frame':int(indices[i]),'timestamp_s':float(times[i]),
            'left_foot_mesh_min_height_m':d[0],'right_foot_mesh_min_height_m':d[1],
            'all_mesh_min_height_m':min(allheights),'lowest_mesh_body':model.body(int(model.geom_bodyid[mesh_geoms[worst]])).name,
            'configured_self_contact_below_minus1mm':has_self})
        if (i+1)%500==0:print('FK/geometry checked',i+1,'/',len(q),flush=True)
    assert fkerror<1e-8
    distances=np.asarray(distances);foot_frame=int(np.unravel_index(distances.argmin(),distances.shape)[0])
    with (out/'frames.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    bad=[]
    for i in np.where((step>=30).any(axis=1))[0]:
        jn=int(step[i].argmax());bad.append({'output_before':int(i),'output_after':int(i+1),'source_before':int(indices[i]),'source_after':int(indices[i+1]),'time_s':float(times[i]),'joint':names[jn],'step_deg':float(step[i,jn])})
    with (out/'large_steps.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['output_before','output_after','source_before','source_after','time_s','joint','step_deg']);w.writeheader();w.writerows(bad)
    by_body={}
    with (folder/'mapping_errors.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['table']!='ik_match_table2':continue
            b=by_body.setdefault(row['robot_body'],{'p':[],'r':[]});b['p'].append(float(row['position_error_m']));b['r'].append(float(row['orientation_error_deg']))
    tracking={b:{'position_mean_m':float(np.mean(v['p'])),'position_p95_m':float(np.percentile(v['p'],95)),'orientation_mean_deg':float(np.mean(v['r']))} for b,v in by_body.items()}
    # Compare the same mapped body source rotation at the robot peak, without claiming causation.
    mapping=json.loads((ROOT/report['ik_config_path']).read_text(encoding='utf-8'))
    peak_body=names[j].removesuffix('_joint')+'_link'
    human_name=mapping['ik_match_table2'].get(peak_body,[None])[0]
    source_at_peak=None
    if human_name in t['human_joint_names'].tolist():
        hi=t['human_joint_names'].tolist().index(human_name)
        rr=Rotation.from_quat(t['human_quaternions_wxyz'][k:k+2,hi],scalar_first=True)
        source_at_peak=float(np.degrees((rr[0].inv()*rr[1]).magnitude()))
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'motion_id':'cmu:85_14',
        'question':'Is the existing full 85_14 G1 export ready to be admitted as a training reference?',
        'status':'NOT_ACCEPTED_AS_TRAINING_REFERENCE','scope':'Read-only exception explicitly requested by user; no modification or tuning of this or other motions',
        'code_sha256':sha(__file__),'source':str(source.relative_to(ROOT)),'source_sha256':sha(source),
        'run':str(folder.relative_to(ROOT)),'trace_sha256':sha(folder/'trace.npz'),'report_sha256':sha(folder/'report.json'),
        'input_hash_matches_current':input_status,'gmr_commit':report['gmr_commit'],'conventions':report['conventions'],
        'time':report['time'],'source_finite_and_layout_consistent':True,'export_npz_trace_pickle_agree':True,
        'whole_clip_sampling_preserved':True,'robot_fk_max_abs_difference_m':fkerror,
        'max_quaternion_norm_error':float(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1).max()),'max_joint_limit_violation_rad':float(violations.max()),
        'motion':{'max_joint_step_deg':float(step.max()),'peak_joint':names[j],'peak_source_pair':indices[k:k+2].tolist(),
            'peak_output_pair':[int(k),int(k+1)],'peak_time_s':float(times[k]),'mapped_human_body_at_peak':human_name,'human_world_orientation_step_at_peak_deg':source_at_peak,
            'intervals_ge30deg':len(bad),'intervals_ge30deg_after_first_three':int((step[3:]>=30).any(axis=1).sum()),
            'max_step_after_first_three_deg':float(step[after_k,after_j]),'peak_after_first_three_joint':names[after_j],
            'peak_after_first_three_source_pair':indices[after_k:after_k+2].tolist(),
            'max_joint_velocity_rad_s':float(np.abs(velocity).max()),'max_root_step_m':float(rstep.max()),'max_root_rotation_step_deg':float(root_angle.max())},
        'geometry':{'foot_mesh_min_height_m':float(distances.min()),'left_right_min_height_m':distances.min(axis=0).tolist(),
            'frames_foot_below_minus1mm':int((distances<-.001).any(axis=1).sum()),'frames_foot_below_minus1cm':int((distances<-.01).any(axis=1).sum()),
            'worst_foot_output_frame':foot_frame,'worst_foot_source_frame':int(indices[foot_frame]),'worst_foot_time_s':float(times[foot_frame]),
            'all_mesh_min_height_m':float(min(r['all_mesh_min_height_m'] for r in rows)),
            'configured_self_contact_frames_below_minus1mm':contact_frames,'configured_self_contact_pairs':contacts},
        'tracking_table2':tracking,'label_status':'unreviewed: BreakSequencewithFlips does not establish multiple consecutive backflips',
        'review_thresholds':{'joint_step_deg':30,'foot_penetration_m':.001,'note':'Review triggers, not hardware/actuator or training admission standards'},
        'limitations':['No original C3D clock verification; declared metadata agrees at 120 Hz',
            'No exact full-body triangle intersection test; configured collision proxies are incomplete',
            'No foot/hand support-phase, sliding or dynamic tracking validation',
            'No semantic approval, new visualization, filtering, cutting, IK or training'],
        'environment':{k:importlib.metadata.version(k) for k in ('numpy','scipy','mujoco')}}
    save(out/'report.json',result)
    save(ROOT/'evaluation/reports/cmu85_14_readiness_v1.json',result)
    print(json.dumps({'motion':result['motion'],'geometry':{k:v for k,v in result['geometry'].items() if k!='configured_self_contact_pairs'},'tracking_hands':{k:v for k,v in tracking.items() if 'wrist' in k}},indent=2),flush=True)


if __name__=='__main__':main()
