"""Apply paper section IV literally to existing full CMU human FK inputs.

This is a disclosed paper-method implementation, not reproduction of the paper's
LAFAN1 benchmark. Upstream numeric costs are used where the paper omits values.
No temporal/contact/dynamics repair or training is performed.
"""
import argparse,copy,csv,hashlib,json,pickle,shutil,subprocess,sys
from contextlib import redirect_stdout
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import numpy as np,mujoco,mink
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params
from retarget_projects_g1 import portable_export


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,r):p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/experiments/0004_paper_gmr.json');p.add_argument('--mapping',type=Path);p.add_argument('--human-input-manifest',type=Path);p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    parent=a.parent.resolve();out=a.output.resolve();pr=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    expected=Path(pr['source_path']).parent.parent/'outputs/unitree_g1'/pr['source']['motion_id'].replace(':','_')
    if out.parent!=expected or not out.name.startswith('run_'):raise ValueError('Use the owning motion output tree')
    source=Path(pr['source_path']);assert sha(source)==pr['source']['sha256']
    config_path=a.config.resolve();c=json.loads(config_path.read_text())
    revision=subprocess.check_output(['git','-C',str(ROOT/'third_party/GMR'),'rev-parse','HEAD'],text=True).strip();assert revision==c['upstream_revision']
    assert subprocess.check_output(['git','-C',str(ROOT/'third_party/GMR'),'status','--porcelain'],text=True).strip()==''
    out.mkdir(parents=True,exist_ok=False)
    original_mapping=(a.mapping or ROOT/c['base_mapping']).resolve();mapping=json.loads(original_mapping.read_text());changes=[]
    for body,entry in mapping['ik_match_table1'].items():
        if body not in c['first_stage_position_bodies'] and entry[1]!=0:changes.append({'body':body,'original_position_cost':entry[1],'paper_position_cost':0});entry[1]=0
    write(out/'mapping.json',mapping);shutil.copyfile(config_path,out/'algorithm.json');shutil.copyfile(__file__,out/'producer.py')
    with np.load(parent/'trace.npz',allow_pickle=False) as z:t={k:z[k].copy() for k in z.files if k in ['timestamps_s','source_frame_indices','human_positions_m','human_quaternions_wxyz','human_joint_names','human_parents']}
    human_variant=None;human_files=[]
    if a.human_input_manifest:
        manifest=a.human_input_manifest.resolve();human_variant=json.loads(manifest.read_text(encoding='utf-8'))
        assert human_variant['original_source_sha256']==sha(source) and human_variant['motion_id']==pr['source']['motion_id']
        for name,digest in human_variant['input_hashes'].items():assert sha(ROOT/name)==digest,name
        trace=ROOT/human_variant['human_trace'];assert sha(trace)==human_variant['human_trace_sha256']
        with np.load(trace,allow_pickle=False) as z:variant={k:z[k].copy() for k in t}
        for k in ['human_joint_names','human_parents']:assert np.array_equal(variant[k],t[k]),k
        if human_variant.get('grid_policy','retain_parent_grid')=='native_source_grid':
            with np.load(source,allow_pickle=False) as z:source_fps=float(z['mocap_frame_rate']);source_count=len(z['root_orient'])
            assert np.array_equal(variant['source_frame_indices'],np.arange(source_count))
            assert np.allclose(variant['timestamps_s'],np.arange(source_count)/source_fps,atol=1e-10)
            assert variant['human_positions_m'].shape==(source_count,)+t['human_positions_m'].shape[1:]
            assert variant['human_quaternions_wxyz'].shape==(source_count,)+t['human_quaternions_wxyz'].shape[1:]
        else:
            for k in ['timestamps_s','source_frame_indices']:assert np.array_equal(variant[k],t[k]),k
            assert variant['human_positions_m'].shape==t['human_positions_m'].shape and variant['human_quaternions_wxyz'].shape==t['human_quaternions_wxyz'].shape
        assert np.isfinite(variant['human_positions_m']).all() and np.isfinite(variant['human_quaternions_wxyz']).all()
        t=variant;human_files=[manifest,trace,ROOT/human_variant.get('human_source',human_variant.get('corrected_source'))]
    times=t['timestamps_s'];frame_dt=float(np.median(np.diff(times)));assert np.allclose(np.diff(times),frame_dt,atol=1e-10)
    fps=1/frame_dt;output_time=copy.deepcopy(pr['time']);output_time.update(target_fps=fps,output_frames=len(times),first_source_index=float(t['source_frame_indices'][0]),last_source_index=float(t['source_frame_indices'][-1]),timestamp_span_s=float(times[-1]-times[0]),stride=float(np.median(np.diff(t['source_frame_indices']))))
    xml=ROOT/c['robot_model'];params.ROBOT_XML_DICT['unitree_g1']=xml;params.IK_CONFIG_DICT['smplx']['unitree_g1']=out/'mapping.json'
    with (out/'setup.log').open('w') as f,redirect_stdout(f):s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=pr['human_adapter']['height_proxy_m'],solver=c['solver'],damping=c['damping'],use_velocity_limit=False,verbose=False)
    m=s.model;d=mujoco.MjData(m);dt=float(m.opt.timestep);limits=[mink.ConfigurationLimit(m)];qraw=[];initial=[];stage_rows=[];scaled=[];target_names=list(s.human_scale_table)
    assert all(isinstance(task,mink.FrameTask) for task in s.tasks1+s.tasks2)
    task_lm=float(c.get('frame_task_lm_damping',1.0))
    if task_lm<0:raise ValueError('Frame-task LM damping must be nonnegative')
    for task in s.tasks1+s.tasks2:task.lm_damping=task_lm
    def loss(tasks):return float(sum(np.dot(task.cost*task.compute_error(s.configuration),task.cost*task.compute_error(s.configuration)) for task in tasks))
    for i in range(len(times)):
        human={n:(t['human_positions_m'][i,j].copy(),t['human_quaternions_wxyz'][i,j].copy()) for j,n in enumerate(t['human_joint_names'].tolist())};s.update_targets(copy.deepcopy(human),offset_to_ground=False)
        if i==0:
            pos,quat=s.scaled_human_data[s.human_root_name];R=Rotation.from_quat(quat,scalar_first=True).as_matrix();yaw=float(np.arctan2(R[1,0],R[0,0]));pose=m.qpos0.copy();pose[:3]=pos;pose[3:7]=Rotation.from_euler('z',yaw).as_quat(scalar_first=True);s.configuration.update(pose)
        elif not np.array_equal(s.configuration.data.qpos,qraw[-1]):raise AssertionError('Lost previous-frame warm start')
        initial.append(s.configuration.data.qpos.copy())
        for stage,tasks in [(1,s.tasks1),(2,s.tasks2)]:
            before=loss(tasks);reason='maximum_10_solves'
            for iteration in range(c['max_solves_per_stage']):
                velocity=mink.solve_ik(s.configuration,tasks,dt,c['solver'],c['damping'],limits=limits);s.configuration.integrate_inplace(velocity,dt);after=loss(tasks)
                stage_rows.append({'output_frame':i,'time_s':float(times[i]),'stage':stage,'solve':iteration+1,'objective_before':before,'objective_after':after,'absolute_change':abs(before-after)})
                change=abs(before-after);before=after
                if change<c['absolute_objective_change_tolerance']:reason='absolute_objective_change_below_0.001';break
            stage_rows[-1]['stop_reason']=reason
        pose=s.configuration.data.qpos.copy();assert np.isfinite(pose).all();qraw.append(pose);scaled.append(np.stack([s.scaled_human_data[n][0] for n in target_names]))
        if (i+1)%100==0:print(f'Paper sequential IK {i+1}/{len(times)}',flush=True)
    qraw=np.array(qraw);raw_min=np.inf
    for pose in qraw:d.qpos[:]=pose;mujoco.mj_forward(m,d);raw_min=min(raw_min,float(d.xpos[1:,2].min()))
    q=qraw.copy();q[:,2]-=raw_min
    np.savez_compressed(out/'raw_before_height.npz',qpos_wxyz=qraw,initial_qpos_wxyz=np.array(initial),timestamps_s=times,source_frame_indices=t['source_frame_indices'])
    body_names=[m.body(i).name or 'world' for i in range(m.nbody)];joint_names=[m.joint(i).name for i in range(m.njnt) if m.jnt_type[i]!=mujoco.mjtJoint.mjJNT_FREE];fk=[];rows=[];errors=[];target_lookup={n:j for j,n in enumerate(target_names)}
    for i,pose in enumerate(q):
        d.qpos[:]=pose;mujoco.mj_forward(m,d);fk.append(d.xpos.copy());rows.append({'output_frame':i,'source_frame':int(t['source_frame_indices'][i]),'time_s':float(times[i]),'root_z_m':float(pose[2]),'minimum_body_origin_z_m':float(d.xpos[1:,2].min())})
        for body,entry in mapping['ik_match_table2'].items():
            if entry[0] in target_lookup:errors.append({'output_frame':i,'body':body,'position_error_m':float(np.linalg.norm(d.xpos[m.body(body).id]-scaled[i][target_lookup[entry[0]]]))})
    t.update(qpos_wxyz=q,robot_positions_m=np.array(fk),robot_body_names=np.array(body_names),robot_parents=m.body_parentid.copy(),robot_joint_names=np.array(joint_names),scaled_target_positions_m=np.array(scaled),scaled_target_names=np.array(target_names))
    np.savez_compressed(out/'trace.npz',**t)
    with (out/'robot_motion.pkl').open('wb') as f:pickle.dump({'fps':fps,'root_pos':q[:,:3],'root_rot':q[:,[4,5,6,3]],'dof_pos':q[:,7:],'local_body_pos':None,'link_body_list':None},f)
    for name,data in [('iterations.csv',stage_rows),('frames.csv',rows),('mapping_errors.csv',errors)]:
        keys=sorted({k for x in data for k in x})
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(data)
    provenance=[config_path,xml,original_mapping,out/'mapping.json',Path(__file__).resolve(),parent/'trace.npz',source,ROOT/'third_party/GMR/general_motion_retargeting/motion_retarget.py']+human_files
    report={'created_at_utc':datetime.now(timezone.utc).isoformat(),'status':'complete_paper_method_baseline_not_training_approval','training_eligible':False,'quality_status':'pending_review','config':c,'source':pr['source'],'source_path':str(source),'gmr_commit':revision,'ik_config_path':str((out/'mapping.json').relative_to(ROOT)),'human_adapter':pr['human_adapter'],'time':pr['time'],'conventions':pr['conventions'],'parent_human_trace':str((parent/'trace.npz').relative_to(ROOT)),'input_hashes':{str(p.relative_to(ROOT)):sha(p) for p in provenance},'paper_mapping_changes':changes,'height_correction':{'policy':c['height_policy'],'raw_minimum_m':raw_min,'constant_root_z_shift_m':-raw_min,'post_minimum_body_origin_z_m':min(x['minimum_body_origin_z_m'] for x in rows)},'ik':{'solver':c['solver'],'integration_dt_s':dt,'max_solves_per_stage':10,'objective_stop':'absolute change of weighted squared residual <0.001','first_pose':'scaled root position and aligned human-root yaw; default robot hinges','previous_frame_initialization_verified':True,'allowed_limits':['ConfigurationLimit'],'task_types':['FrameTask']},'extensions_enabled':[],'limitations':['CMU SMPL-X input: not a reproduction of LAFAN1/BeyondMimic benchmark','Numeric weights and damping are upstream choices, not fully specified paper values','Upstream stage1 hand-position weights are zero; foot-position weights nonzero','Height correction uses non-world body origins, not mesh/sole/palm surface vertices','No temporal regularization, posture task, velocity limit, self-collision/contact/dynamics constraint or support-target overlay','Raw and height-corrected full clips preserved; quality and training admission pending']}
    report['human_input_variant']=human_variant
    report['time']=output_time
    report['ik']['frame_task_lm_damping']=task_lm
    write(out/'report.json',report);portable_export(out,report);category=json.loads((parent/'category.json').read_text(encoding='utf-8'));category.update(batch_id=out.name,quality_status='pending_review',training_eligible=False);write(out/'category.json',category)
    write(out/'integrity.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    print(json.dumps({'output':str(out),'frames':len(q),'height_shift_m':-raw_min,'training_eligible':False},indent=2),flush=True)


if __name__=='__main__':main()
