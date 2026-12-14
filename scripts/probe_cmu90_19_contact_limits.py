"""Isolated last-frame counterfactual: does the GMR hip range restrict support?

Same seed, goals, costs and geometry, change ONLY two hip pitch ranges to values
in the shipped URDF. This does not create a temporal motion or select a model.
"""
import copy,hashlib,json,sys,xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import mink,mujoco,numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.mesh_separation import MeshSeparation


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    out=ROOT/'evaluation/diagnostics/cmu90_19_contact_hip_limit_probe_v2';out.mkdir(parents=True,exist_ok=False)
    parent=ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2'
    seed=ROOT/'evaluation/diagnostics/cmu90_19_temporal_contact_v1/motion.npz';anchor_path=ROOT/'evaluation/diagnostics/cmu90_19_temporal_collision_v2/contact_audit/anchors.json'
    r=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    with np.load(parent/'trace.npz',allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
    with np.load(seed,allow_pickle=False) as z:pose=z['qpos_wxyz'][-1].copy()
    index=len(t['qpos_wxyz'])-1
    params.ROBOT_XML_DICT['unitree_g1']=ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml';params.IK_CONFIG_DICT['smplx']['unitree_g1']=parent/'mapping.json'
    with (out/'setup.log').open('w',encoding='utf-8') as f,redirect_stdout(f):s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=r['human_adapter']['height_proxy_m'],verbose=False)
    human={n:(t['human_positions_m'][index,j].copy(),t['human_quaternions_wxyz'][index,j].copy()) for j,n in enumerate(t['human_joint_names'].tolist())};s.update_targets(copy.deepcopy(human),offset_to_ground=False)
    m=s.model;conf=mink.Configuration(m);names=t['robot_joint_names'].tolist();sv=np.r_[2,4,np.arange(6,35)];x0=np.r_[pose[2],0.,pose[7:]];base_rotation=Rotation.from_quat(pose[3:7],scalar_first=True)
    def compose(x):
        p=pose.copy();p[2]=x[0];p[7:]=x[2:];p[3:7]=(base_rotation*Rotation.from_rotvec([0,x[1],0])).as_quat(scalar_first=True);return p
    anchor_document=json.loads(anchor_path.read_text(encoding='utf-8'));anchors=[a for a in anchor_document['anchors'] if a['start_output_frame']<=index<=a['end_output_frame']]
    geoms=[]
    for g in range(m.ngeom):
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            mesh=m.geom_dataid[g];a=m.mesh_vertadr[mesh];n=m.mesh_vertnum[mesh];geoms.append((g,m.mesh_vert[a:a+n].astype(float)))
    separation=MeshSeparation(m);ranges=np.array([m.joint(n).range.copy() for n in names]);urdf=ROOT/'third_party/GMR/assets/unitree_g1/g1_custom_collision_29dof.urdf';tree=ET.parse(urdf).getroot();changed={}
    for name in ['left_hip_pitch_joint','right_hip_pitch_joint']:
        node=tree.find(f"joint[@name='{name}']");limit=node.find('limit');changed[name]=[float(limit.get('lower')),float(limit.get('upper'))]
        assert np.allclose(np.fromstring(node.find('axis').get('xyz'),sep=' '),m.joint(name).axis)
        assert np.allclose(np.fromstring(node.find('origin').get('xyz'),sep=' '),m.body(name.replace('_joint','_link')).pos)
    def evaluate(x):
        p=compose(x);conf.update(p);data=conf.data;errors=[];jac=[];constraints=[];cj=[];jp=np.zeros((3,m.nv));jb=jp.copy()
        for task in s.tasks2:errors.append(task.cost*task.compute_error(conf));jac.append(task.cost[:,None]*task.compute_jacobian(conf)[:,sv])
        for a in anchors:
            b=m.body(a['body']).id;point=data.xpos[b]+data.xmat[b].reshape(3,3)@a['body_local_point'];errors.append(80*(point-a['world_target']))
            mujoco.mj_jac(m,data,jp,None,point,b);jac.append(80*jp[:,sv])
        cost=np.sqrt(np.r_[100.,100.,np.full(29,.01)]);errors.append(cost*(x-x0));jac.append(np.diag(cost))
        for g,vertices in geoms:
            heights=vertices@data.geom_xmat[g].reshape(3,3)[2]+data.geom_xpos[g,2];k=int(heights.argmin());point=data.geom_xmat[g].reshape(3,3)@vertices[k]+data.geom_xpos[g]
            mujoco.mj_jac(m,data,jp,None,point,int(m.geom_bodyid[g]));constraints.append(float(heights[k]));cj.append(jp[2,sv].copy())
        segment=np.zeros(6)
        for a,b in separation.pairs:
            distance=float(mujoco.mj_geomDistance(m,data,int(a),int(b),.08,segment));constraints.append(distance-.0005)
            if abs(distance)<1e-12 or distance>=.08-1e-10:cj.append(np.zeros(31));continue
            mujoco.mj_jac(m,data,jp,None,segment[:3],int(m.geom_bodyid[a]));mujoco.mj_jac(m,data,jb,None,segment[3:],int(m.geom_bodyid[b]));cj.append(((segment[3:]-segment[:3])/distance@(jb-jp))[sv])
        return np.concatenate(errors),np.vstack(jac),np.array(constraints),np.vstack(cj)
    e,j,_,_=evaluate(x0);ep=x0.copy();em=x0.copy();ep[1]+=1e-6;em[1]-=1e-6
    jac_error=float(np.abs((evaluate(ep)[0]-evaluate(em)[0])/2e-6-j[:,1]).max());assert jac_error<1e-4,jac_error
    results={};poses={}
    for variant in ['original_hip_limits','urdf_hip_limits_only','original_limits_free_root_pitch']:
        bounds=np.vstack([[0.,3.],[0.,0.],ranges.copy()])
        if variant=='urdf_hip_limits_only':
            for name,value in changed.items():bounds[2+names.index(name)]=value
        if variant=='original_limits_free_root_pitch':bounds[1]=[-np.pi/4,np.pi/4]
        cache={}
        def ev(x):
            if 'x' not in cache or not np.array_equal(cache['x'],x):cache['x']=x.copy();cache['v']=evaluate(x)
            return cache['v']
        answer=minimize(lambda x:float(ev(x)[0]@ev(x)[0]),x0,jac=lambda x:2*ev(x)[1].T@ev(x)[0],method='SLSQP',bounds=bounds,
            constraints=[{'type':'ineq','fun':lambda x:ev(x)[2],'jac':lambda x:ev(x)[3]}],options={'maxiter':300,'ftol':1e-7})
        e,_,c,_=evaluate(answer.x);p=compose(answer.x);poses[variant]=p
        contacts=[]
        for a in anchors:
            b=m.body(a['body']).id;point=conf.data.xpos[b]+conf.data.xmat[b].reshape(3,3)@a['body_local_point'];contacts.append({'body':a['body'],'height_m':float(point[2]),'target_error_m':float(np.linalg.norm(point-a['world_target']))})
        results[variant]={'success':bool(answer.success),'message':answer.message,'iterations':int(answer.nit),'objective':float(e@e),'min_constraint_m':float(c.min()),'root_z_m':float(p[2]),'contact_points':contacts,
            'root_pitch_delta_rad':float(answer.x[1]),'hip_pitch_rad':{name:float(p[int(m.jnt_qposadr[m.joint(name).id])]) for name in changed}}
        print(json.dumps({variant:results[variant]},indent=2),flush=True)
    np.savez_compressed(out/'isolated_poses_not_a_motion.npz',**poses)
    report={'status':'isolated_kinematic_counterfactual_not_motion_or_training_approval','output_frame':index,'source_frame':int(t['source_frame_indices'][index]),'changed_hip_ranges_rad':changed,
        'urdf_path':str(urdf.relative_to(ROOT)),'urdf_sha256':sha(urdf),'seed_sha256':sha(seed),'anchors_sha256':sha(anchor_path),'code_sha256':sha(__file__),'parent_trace_sha256':sha(parent/'trace.npz'),
        'root_pitch_jacobian_max_abs_error':jac_error,'results':results,'limitations':['Only one posture, no trajectory continuity','Does not select hardware or training model ranges','Source contact labels remain inferred','Original robot XML and defaults unchanged']}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
