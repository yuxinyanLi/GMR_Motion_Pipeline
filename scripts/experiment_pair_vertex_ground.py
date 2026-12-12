"""Only 88_05/90_19: verify foot mesh penetration, then test IK ground limits.

Explicit foot-hull vertex/plane constraints with recovery; no post-hoc root translation.
Any extra IK passes restore geometric feasibility with the same frame targets
and previous-frame posture target. No dynamics or contact-phase claim.
"""
import copy
import argparse
from contextlib import redirect_stdout
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT));sys.path.insert(0,str(PROJECT/'third_party/GMR'))
from motion_pipeline.ground_plane_limit import GroundPlaneVertexLimit
import mink,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def foot_geoms(model):
    return [int(g) for side in ('left','right') for g in np.where(model.geom_bodyid==model.body(side+'_ankle_roll_link').id)[0]
            if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH]


def clearance(model,data,geoms):
    floor=model.geom('floor').id;normal=data.geom_xmat[floor].reshape(3,3)[:,2];origin=data.geom_xpos[floor]
    values=[]
    for g in geoms:
        mesh=int(model.geom_dataid[g]);a=int(model.mesh_vertadr[mesh]);n=int(model.mesh_vertnum[mesh]);v=model.mesh_vert[a:a+n]
        direction=data.geom_xmat[g].reshape(3,3).T@normal
        values.append(float((v@direction).min()+(data.geom_xpos[g]-origin)@normal))
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=PROJECT/'evaluation/diagnostics/pair_ground_vertex_v2')
    output=parser.parse_args().output
    if output.exists():raise FileExistsError('Keep previous evidence')
    output.mkdir(parents=True,exist_ok=False)
    prior_root=PROJECT/'evaluation/diagnostics/pair_target_costs_v1'
    prior=json.loads((prior_root/'report.json').read_text(encoding='utf-8'))
    xml=PROJECT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml';params.ROBOT_XML_DICT['unitree_g1']=xml
    results={}
    for mid,factor,posture_cost in (('88_05','5',5.),('90_19','4',1.)):
        oldcase=prior['cases'][mid];folder=PROJECT/oldcase['run'];report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        mapping=prior_root/mid/f'factor_{factor}.json'
        initial=None if isinstance(oldcase['initial_qpos'],str) else np.array(oldcase['initial_qpos'])
        with np.load(prior_root/mid/f'factor_{float(factor)}.npz',allow_pickle=False) as z:expected=z['qpos_wxyz']
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            hp=z['human_positions_m'];hq=z['human_quaternions_wxyz'];hn=z['human_joint_names'].tolist()
            times=z['timestamps_s'];indices=z['source_frame_indices'];names=z['robot_joint_names'].tolist()
        frames=[{n:(hp[i,j].copy(),hq[i,j].copy()) for j,n in enumerate(hn)} for i in range(len(times))]
        case_dir=output/mid;case_dir.mkdir();variants={}
        with (case_dir/'solver.log').open('w',encoding='utf-8') as log,redirect_stdout(log):
            for enabled in (False,True):
                params.IK_CONFIG_DICT['smplx']['unitree_g1']=mapping
                s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=report['human_adapter']['height_proxy_m'],
                    solver=report['config']['solver'],damping=report['config']['damping'],verbose=False,use_velocity_limit=False)
                if initial is not None:s.configuration.update(initial)
                model=s.model;geoms=foot_geoms(model);floor=model.geom('floor').id
                if len(geoms)!=2:raise ValueError('Unexpected foot geometry set')
                if enabled:
                    limit=GroundPlaneVertexLimit(model,geoms,floor,minimum_clearance=.005)
                    s.ik_limits.append(limit)
                posture=mink.PostureTask(model,cost=posture_cost);q=[];distances=[];extra=[]
                targets=[]
                for i,frame in enumerate(frames):
                    if i:
                        if i==1:s.tasks1.append(posture);s.tasks2.append(posture)
                        posture.set_target(s.configuration.q.copy())
                    pose=s.retarget(copy.deepcopy(frame),offset_to_ground=False)
                    actual=clearance(model,s.configuration.data,geoms);passes=0
                    while enabled and min(actual)<-1e-5 and passes<3:
                        pose=s.retarget(copy.deepcopy(frame),offset_to_ground=False)
                        actual=clearance(model,s.configuration.data,geoms);passes+=1
                    q.append(pose);distances.append(actual);extra.append(passes);targets.append(copy.deepcopy(s.scaled_human_data))
                    if (i+1)%100==0:
                        print(f'{mid} ground={enabled}: {i+1}/{len(frames)}',file=sys.__stdout__,flush=True)
                q=np.stack(q);distances=np.asarray(distances)
                if not enabled and not np.array_equal(q,expected):raise ValueError('Ground-control reproduction failed')
                if not np.isfinite(q).all():raise ValueError('Nonfinite solution')
                # Evaluate hand and foot tracking against the same mapped targets.
                data=mujoco.MjData(model);parts={b:{'p':[],'r':[]} for b in ('left_wrist_yaw_link','right_wrist_yaw_link','left_toe_link','right_toe_link')}
                spec=json.loads(mapping.read_text(encoding='utf-8'))
                for i,target in enumerate(targets):
                    data.qpos[:]=q[i];mujoco.mj_forward(model,data)
                    for body,v in parts.items():
                        name=spec['ik_match_table2'][body][0];pos,quat=target[name];bid=model.body(body).id
                        v['p'].append(float(np.linalg.norm(data.xpos[bid]-pos)))
                        v['r'].append(float(np.degrees((Rotation.from_quat(quat,scalar_first=True).inv()*Rotation.from_matrix(data.xmat[bid].reshape(3,3))).magnitude())))
                step=np.degrees(np.abs(np.diff(q[:,7:],axis=0)));k,j=np.unravel_index(step.argmax(),step.shape)
                label='ground_limit' if enabled else 'control'
                variants[label]={'min_foot_surface_clearance_m':float(distances.min()),
                    'frames_foot_below_minus_1mm':int((distances<-.001).any(axis=1).sum()),
                    'left_min_clearance_m':float(distances[:,0].min()),'right_min_clearance_m':float(distances[:,1].min()),
                    'max_joint_step_deg':float(step.max()),'peak_joint':names[j],'peak_source_pair':indices[k:k+2].tolist(),
                    'intervals_ge_30deg':int((step>=30).any(axis=1).sum()),
                    'extra_feasibility_passes':int(sum(extra)),'frames_still_below_tolerance':int((distances<-1e-5).any(axis=1).sum()),
                    'per_body':{b:{'position_mean_m':float(np.mean(v['p'])),'orientation_mean_deg':float(np.mean(v['r']))} for b,v in parts.items()}}
                np.savez_compressed(case_dir/f'{label}.npz',qpos_wxyz=q,source_frame_indices=indices,timestamps_s=times,
                    robot_joint_names=np.array(names),foot_surface_clearance_m=distances,extra_feasibility_passes=np.array(extra))
        results[mid]={'source_report_sha256':sha(folder/'report.json'),'source_trace_sha256':sha(folder/'trace.npz'),
            'mapping_path':str(mapping.relative_to(PROJECT)),'mapping_sha256':sha(mapping),'initial_qpos':oldcase['initial_qpos'],
            'posture_cost':posture_cost,'time':report['time'],'conventions':report['conventions'],'input_hashes':report['input_hashes'],
            'parent_input_hashes':report.get('parent_input_hashes',{}),'gmr_commit':report['gmr_commit'],'variants':variants,'control_exactly_reproduced':True}
        print(mid,json.dumps(variants,indent=2),flush=True)
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'question':'Can explicit foot-mesh/ground inequalities remove sampled penetration without unacceptable pose changes?',
        'hypothesis':'The prior FK playback has no floor constraints; adding signed-distance inequalities should prevent mesh-plane overlap',
        'code_sha256':sha(__file__),'limit_code_sha256':sha(PROJECT/'motion_pipeline/ground_plane_limit.py'),'robot_xml_sha256':sha(xml),'minimum_clearance_m':.005,'plane_constraint':'All foot convex-hull vertices, including separation recovery for existing penetration',
        'in_memory_model_changes':'None; exact plane constraints use all convex-hull vertices of the original two foot meshes',
        'feasibility_policy':'Up to 3 additional retarget passes if exact mesh/plane clearance is below -1e-5 m; original frame and posture targets fixed',
        'cases':results,'quality_status':'pending_review',
        'limitations':['Only sampled foot-surface penetration is assessed; no continuous-time clearance guarantee',
            'Nonpenetration does not establish support contact, foot sliding, self-collision or dynamics',
            'Hand-ground alignment remains a separate task; no other motions processed'],
        'output_hashes':{str(p.relative_to(output)):sha(p) for p in output.rglob('*.npz')}}
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
