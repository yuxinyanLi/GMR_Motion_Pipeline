"""90_19 controlled tests of posture cost, stage schedule and IK initialization.

Window mode reproduces the saved baseline, then changes only 3 posture weights.
Full mode checks the entire clip; neither mode approves a training reference.
"""
import argparse,copy,csv,hashlib,json,sys
from contextlib import redirect_stdout
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import mink,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.ground_plane_limit import GroundPlaneVertexLimit


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full',action='store_true');p.add_argument('--policy',choices=['shoulder_posture','stage2_tracking','reverse_initialization'],default='shoulder_posture');args=p.parse_args()
    prefix='cmu90_19_shoulder_posture' if args.policy=='shoulder_posture' else ('cmu90_19_stage2_tracking' if args.policy=='stage2_tracking' else 'cmu90_19_reverse_initialization')
    out=ROOT/('evaluation/diagnostics/'+prefix+('_full_v1' if args.full else '_window_v1'))
    out.mkdir(exist_ok=False)
    parent=ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2'
    r=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/k)==v for k,v in r['input_hashes'].items())
    with np.load(parent/'trace.npz',allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    start,end=(0,len(t['qpos_wxyz'])-1) if args.full else (390,460)
    params.ROBOT_XML_DICT['unitree_g1']=ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'
    params.IK_CONFIG_DICT['smplx']['unitree_g1']=parent/'mapping.json'
    results={}
    for cost in ((1.,5.) if args.policy=='shoulder_posture' else (1.,2.)):
        label='control' if cost==1 else ('shoulder5' if args.policy=='shoulder_posture' else args.policy);poses=[];fk=[];distances=[];body_errors={b:{'p':[],'r':[]} for b in ['right_wrist_yaw_link','left_wrist_yaw_link','right_shoulder_yaw_link','right_elbow_link','left_toe_link','right_toe_link']}
        with (out/(label+'.log')).open('w',encoding='utf-8') as log,redirect_stdout(log):
            s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=r['human_adapter']['height_proxy_m'],solver=r['config']['solver'],damping=r['config']['damping'],verbose=False,use_velocity_limit=False)
            m=s.model;geoms=[int(g) for side in ('left','right') for g in np.where(m.geom_bodyid==m.body(side+'_ankle_roll_link').id)[0] if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]
            s.ik_limits.append(GroundPlaneVertexLimit(m,geoms,m.geom('floor').id,.005))
            weights=np.ones(m.nv)
            for suffix in ('pitch','roll','yaw'):weights[m.jnt_dofadr[m.joint('right_shoulder_'+suffix+'_joint').id]]=cost if args.policy=='shoulder_posture' else 1.
            posture=mink.PostureTask(m,cost=weights)
            if start:s.configuration.update(t['qpos_wxyz'][start-1])
            reverse_seed=None
            if args.policy=='reverse_initialization' and cost!=1:
                rev=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=r['human_adapter']['height_proxy_m'],solver=r['config']['solver'],damping=r['config']['damping'],verbose=False,use_velocity_limit=False)
                rev.ik_limits.append(GroundPlaneVertexLimit(rev.model,geoms,rev.model.geom('floor').id,.005))
                rp=mink.PostureTask(rev.model,cost=1.);rev.tasks1.append(rp);rev.tasks2.append(rp)
                rev.configuration.update(t['qpos_wxyz'][end])
                reverse_stop=start-1 if start else 0
                for ri in range(end,reverse_stop-1,-1):
                    rp.set_target(rev.configuration.q.copy())
                    rh={n:(t['human_positions_m'][ri,j].copy(),t['human_quaternions_wxyz'][ri,j].copy()) for j,n in enumerate(t['human_joint_names'].tolist())}
                    reverse_seed=rev.retarget(copy.deepcopy(rh),offset_to_ground=False)
                s.configuration.update(reverse_seed)
                np.savez_compressed(out/'reverse_seed.npz',qpos_wxyz=reverse_seed,reverse_start_output_frame=end,reverse_end_output_frame=reverse_stop)

            attached=False;mapping=json.loads((parent/'mapping.json').read_text(encoding='utf-8'))
            for i in range(start,end+1):
                if i:
                    if not attached:s.tasks1.append(posture);s.tasks2.append(posture);attached=True
                    posture.set_target(s.configuration.q.copy())
                h={n:(t['human_positions_m'][i,j].copy(),t['human_quaternions_wxyz'][i,j].copy()) for j,n in enumerate(t['human_joint_names'].tolist())}
                s.use_ik_match_table1=not (args.policy=='stage2_tracking' and cost!=1 and i>0)
                q=s.retarget(copy.deepcopy(h),offset_to_ground=False);poses.append(q);d=s.configuration.data;fk.append(d.xpos.copy())
                floor=m.geom('floor').id;normal=d.geom_xmat[floor].reshape(3,3)[:,2];ds=[]
                for g in geoms:
                    mesh=m.geom_dataid[g];a=m.mesh_vertadr[mesh];n=m.mesh_vertnum[mesh]
                    ds.append(float((m.mesh_vert[a:a+n]@(d.geom_xmat[g].reshape(3,3).T@normal)).min()+(d.geom_xpos[g]-d.geom_xpos[floor])@normal))
                distances.append(ds)
                for b,errors in body_errors.items():
                    human=mapping['ik_match_table2'][b][0];pos,quat=s.scaled_human_data[human];bid=m.body(b).id
                    errors['p'].append(float(np.linalg.norm(d.xpos[bid]-pos)))
                    errors['r'].append(float(np.degrees((Rotation.from_quat(quat,scalar_first=True).inv()*Rotation.from_matrix(d.xmat[bid].reshape(3,3))).magnitude())))
                if (i-start+1)%100==0:print(label,i-start+1,'/',end-start+1,file=sys.__stdout__,flush=True)
        poses=np.stack(poses);distances=np.array(distances)
        if cost==1:assert np.array_equal(poses,t['qpos_wxyz'][start:end+1]),'Baseline reproduction failure'
        previous=(reverse_seed[None] if reverse_seed is not None else t['qpos_wxyz'][start-1:start]) if start else poses[:0]
        step=np.degrees(np.abs(np.diff(np.concatenate([previous,poses])[:,7:],axis=0)))
        k,j=np.unravel_index(step.argmax(),step.shape);names=t['robot_joint_names'].tolist()
        peak_before=(start+k-1 if start else k)
        np.savez_compressed(out/(label+'.npz'),qpos_wxyz=poses,robot_positions_m=np.stack(fk),source_frame_indices=t['source_frame_indices'][start:end+1],timestamps_s=t['timestamps_s'][start:end+1],foot_clearance_m=distances)
        results[label]={'right_shoulder_posture_cost':cost if args.policy=='shoulder_posture' else 1.,'stage_policy':args.policy if cost!=1 else 'original_two_stages','all_other_posture_costs':1.,'max_joint_step_deg':float(step.max()),'peak_joint':names[j],'peak_source_pair':t['source_frame_indices'][peak_before:peak_before+2].tolist(),
            'right_shoulder_pitch_max_step_deg':float(step[:,names.index('right_shoulder_pitch_joint')].max()),
            'min_foot_clearance_m':float(distances.min()),'penetrating_foot_frames':int((distances<0).any(axis=1).sum()),
            'body_errors':{b:{'position_mean_m':float(np.mean(v['p'])),'position_p95_m':float(np.percentile(v['p'],95)),'position_max_m':float(np.max(v['p'])),'orientation_mean_deg':float(np.mean(v['r']))} for b,v in body_errors.items()}}
        print(label,json.dumps(results[label]),flush=True)
    questions={'shoulder_posture':'Can shoulder posture regularization reduce the excursion without losing fidelity?',
        'stage2_tracking':'Does stage2-only tracking after initialization improve the saved trajectory?',
        'reverse_initialization':'Can reverse-derived initialization improve forward tracking with all original goals and costs unchanged?'}
    policies={'shoulder_posture':'Only right shoulder posture costs change 1->5, both stages. Source, initial state, mapping and limits unchanged.',
        'stage2_tracking':'Only stage scheduling changes: both stages at frame zero, stage2 alone afterwards. All table2 targets remain active.',
        'reverse_initialization':'Only forward initial qpos changes, from reverse IK seeded at saved final pose. Original two stages, targets, costs, posture1, limits and sampling remain unchanged.'}
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'question':questions[args.policy],
        'code_sha256':sha(__file__),'parent_run':str(parent.relative_to(ROOT)),'parent_report_sha256':sha(parent/'report.json'),'parent_trace_sha256':sha(parent/'trace.npz'),
        'input_hashes':r['input_hashes'],'inherited_source_hashes':r['parent_input_hashes'],'gmr_commit':r['gmr_commit'],'time':r['time'],'conventions':r['conventions'],
        'output_window':[start,end],'full_clip':args.full,'requested_policy':args.policy,'reverse_seed_policy':'Saved end pose -> reverse with original goals, limits and posture1 -> forward with original settings' if args.policy=='reverse_initialization' else None,'baseline_bit_exact':True,'results':results,
        'policy':policies[args.policy],
        'limitations':['Regularization is not a physical velocity bound','No support-phase, sliding, self-collision or dynamics approval','No existing data overwritten, new videos, training or automatic candidate selection']}
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
