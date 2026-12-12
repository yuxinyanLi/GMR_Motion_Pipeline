"""Export only the two ground-checked revisions, preserving all prior runs."""
import copy,csv,hashlib,json,pickle,shutil,sys
from pathlib import Path
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'scripts'));sys.path.insert(0,str(PROJECT/'third_party/GMR'))
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params
from retarget_projects_g1 import portable_export

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def csvwrite(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    exp=PROJECT/'evaluation/diagnostics/pair_ground_vertex_v2';er=json.loads((exp/'report.json').read_text())
    oldruns={'88_05':'run_20261212_group01_native60_candidate','90_19':'run_20261212_group01_posture1'}
    xml=PROJECT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml';params.ROBOT_XML_DICT['unitree_g1']=xml
    for mid,oldrun in oldruns.items():
        parent=PROJECT/f'projects/01_run_up_backflip/outputs/unitree_g1/cmu_{mid}/{oldrun}'
        output=parent.parent/'run_20261212_pair_ground_v2'
        if output.exists():raise FileExistsError('Preserve previous export')
        old=json.loads((parent/'report.json').read_text(encoding='utf-8'));case=er['cases'][mid]
        if sha(parent/'report.json')!=case['source_report_sha256'] or sha(parent/'trace.npz')!=case['source_trace_sha256']:raise ValueError('Parent changed')
        source=exp/mid/'ground_limit.npz'
        if sha(source)!=er['output_hashes'][str(source.relative_to(exp))]:raise ValueError('Experiment changed')
        with np.load(source,allow_pickle=False) as z:
            q=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s'];dist=z['foot_surface_clearance_m']
        with np.load(parent/'trace.npz',allow_pickle=False) as z:trace={k:z[k].copy() for k in z.files}
        if not np.array_equal(indices,trace['source_frame_indices']) or not np.array_equal(times,trace['timestamps_s']):raise ValueError('Sampling changed')
        if dist.min()<0:raise ValueError('Do not export a penetrating candidate')
        mapping=PROJECT/case['mapping_path'];params.IK_CONFIG_DICT['smplx']['unitree_g1']=mapping
        s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=old['human_adapter']['height_proxy_m'],
            solver=old['config']['solver'],damping=old['config']['damping'],verbose=False,use_velocity_limit=False)
        model=s.model;data=mujoco.MjData(model);spec=json.loads(mapping.read_text())
        ids=[j for j in range(model.njnt) if model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE];limits=model.jnt_range[ids];limited=model.jnt_limited[ids].astype(bool)
        rows=[];errors=[];fk=[];names=trace['human_joint_names'].tolist()
        for i in range(len(q)):
            h={n:(trace['human_positions_m'][i,j].copy(),trace['human_quaternions_wxyz'][i,j].copy()) for j,n in enumerate(names)}
            s.update_targets(h,offset_to_ground=False);data.qpos[:]=q[i];mujoco.mj_forward(model,data);fk.append(data.xpos.copy())
            rows.append({'frame':i,'source_frame':int(indices[i]),'time_s':float(times[i]),'root_z_m':float(q[i,2]),
                'left_foot_surface_clearance_m':float(dist[i,0]),'right_foot_surface_clearance_m':float(dist[i,1]),
                'joint_limit_violation_rad':float(np.maximum(np.maximum(limits[:,0]-q[i,7:],q[i,7:]-limits[:,1])[limited],0).max())})
            for table in ('ik_match_table1','ik_match_table2'):
                for body,e in spec[table].items():
                    name,pw,rw,_,_=e;pos,quat=s.scaled_human_data[name];bid=model.body(body).id
                    errors.append({'frame':i,'time_s':float(times[i]),'table':table,'robot_body':body,'human_joint':name,
                        'position_weight':pw,'orientation_weight':rw,'position_error_m':float(np.linalg.norm(data.xpos[bid]-pos)),
                        'orientation_error_deg':float(np.degrees((Rotation.from_quat(quat,scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude()))})
        output.mkdir(parents=True,exist_ok=False);shutil.copyfile(mapping,output/'mapping.json')
        trace['qpos_wxyz']=q;trace['robot_positions_m']=np.stack(fk)
        np.savez_compressed(output/'trace.npz',**trace)
        with (output/'robot_motion.pkl').open('wb') as f:pickle.dump({'fps':60,'root_pos':q[:,:3],'root_rot':q[:,[4,5,6,3]],'dof_pos':q[:,7:],'local_body_pos':None,'link_body_list':None},f)
        csvwrite(output/'frames.csv',rows);csvwrite(output/'mapping_errors.csv',errors)
        profile={'parent_output':str(parent.relative_to(PROJECT)),'experiment_report':str((exp/'report.json').relative_to(PROJECT)),
            'experiment_report_sha256':sha(exp/'report.json'),'experiment_qpos_sha256':sha(source),
            'posture_cost':case['posture_cost'],'initial_qpos':case['initial_qpos'],
            'ground':'All convex-hull vertices of both original foot meshes constrained above a fixed plane; 5 mm target margin',
            'minimum_checked_clearance_m':float(dist.min()),'source_xml_modified':False,
            'hand_weights':'88_05: left wrist orientation cost 0.5 of original; 90_19: wrist position costs 4x original',
            'quality_scope':'Sampled foot nonpenetration verified, support contact and sliding remain unverified'}
        write(output/'profile.json',profile)
        report=copy.deepcopy(old);report['status']='ground_nonpenetrating_numerical_candidate';report['quality_status']='pending_review'
        report['profile']=profile;report['parent_input_hashes']={**old.get('parent_input_hashes',{}),**old['input_hashes']}
        report['ik_config_path']=str((output/'mapping.json').relative_to(PROJECT)).replace('\\','/')
        report['config']=dict(old['config'],ik_config=report['ik_config_path'],posture_cost=case['posture_cost'],ground_clearance_m=.005)
        report['metrics']=dict(case['variants']['ground_limit'],
            max_joint_limit_violation_rad=max(r['joint_limit_violation_rad'] for r in rows),
            position_residual_mean_m=float(np.mean([e['position_error_m'] for e in errors if e['position_weight']])),
            orientation_residual_mean_deg=float(np.mean([e['orientation_error_deg'] for e in errors if e['orientation_weight']])))
        report['input_hashes']={str(p.relative_to(PROJECT)):sha(p) for p in (xml,output/'mapping.json',output/'profile.json',
            PROJECT/'motion_pipeline/ground_plane_limit.py',PROJECT/'scripts/experiment_pair_vertex_ground.py',Path(__file__).resolve())}
        report['limitations']=['Full sampled data preserved; no original results overwritten',
            'Only sampled foot-mesh ground separation verified; no support/contact timing, sliding, self-collision or dynamics approval',
            'Hand position and orientation residuals remain; original human fit is not independently validated',
            'No visualization generated; all earlier videos show earlier versions']
        write(output/'report.json',report);portable_export(output,report)
        category=json.loads((parent/'category.json').read_text(encoding='utf-8'))
        category.update(batch_id=output.name,quality_status='pending_review',parent_output_dir=str(parent.relative_to(PROJECT)),revision_provenance=str((output/'report.json').relative_to(PROJECT)))
        write(output/'category.json',category)
        write(output/'integrity.json',{p.name:sha(p) for p in output.iterdir() if p.is_file()})
        print(mid,'exported',output,len(q),'frames')

if __name__=='__main__':main()
