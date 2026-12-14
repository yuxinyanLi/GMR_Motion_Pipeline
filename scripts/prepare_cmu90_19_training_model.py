"""Build a local diagnostic G1 scene from the user's pinned training-model source.

No upstream files are changed. Virtual fixed GMR toe/hand frames preserve the
training robot's FK; visual hand geoms move to equivalent welded frames only.
The local scene uses nominal plane friction, without training randomization.
"""
import copy,hashlib,json,re,sys,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import mujoco,numpy as np


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    out=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1';dest=out/'training_g1_diagnostic.xml'
    if dest.exists():raise FileExistsError(dest)
    meta=json.loads((out/'upstream_manifest.json').read_text(encoding='utf-8'));meshes=ROOT/'third_party/GMR/assets/unitree_g1/meshes';verified={}
    for x in meta['mesh_blobs']:
        path=meshes/Path(x['path']).name;blob=path.read_bytes();gitsha=hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest();assert gitsha==x['sha']
        verified[path.name]={'git_blob':gitsha,'sha256':sha(path)}
    raw=out/'upstream/g1.xml';tree=ET.parse(raw);root=tree.getroot();root.find('compiler').set('meshdir',str(meshes.resolve()))
    for side in ['left','right']:
        ankle=root.find(f".//body[@name='{side}_ankle_roll_link']");ET.SubElement(ankle,'body',name=side+'_toe_link',pos='0.1 0 -0.02')
        wrist=root.find(f".//body[@name='{side}_wrist_yaw_link']");geom=wrist.find(f"geom[@mesh='{side}_rubber_hand']");pos=geom.attrib.pop('pos');quat=geom.attrib.pop('quat','1 0 0 0');wrist.remove(geom)
        virtual=ET.SubElement(wrist,'body',name=side+'_rubber_hand',pos=pos,quat=quat);virtual.append(geom)
    for geom in root.findall('.//geom'):
        name=geom.get('name','')
        if not name.endswith('_collision'):continue
        foot=bool(re.fullmatch(r'(left|right)_foot[1-7]_collision',name))
        geom.set('contype','1');geom.set('conaffinity','1');geom.set('condim','3' if foot else '1');geom.set('priority','1' if foot else '0')
        if foot:geom.set('friction','0.6 0.005 0.0001')
    ET.SubElement(root.find('worldbody'),'geom',name='diagnostic_floor',type='plane',size='0 0 0.01',condim='3',friction='1 0.005 0.0001',contype='1',conaffinity='1')
    # These are the pinned G1 constants' motor-inertia and gain formulas.
    def reflected(rotors,gears):return rotors[0]*(gears[0]*gears[1])**2+rotors[1]*gears[1]**2+rotors[2]
    arm={'5020':reflected((.139e-4,.017e-4,.169e-4),(1+46/18,1+56/16)),
        '7520_14':reflected((.489e-4,.098e-4,.533e-4),(4.5,1+48/22)),
        '7520_22':reflected((.489e-4,.109e-4,.738e-4),(4.5,5)),
        '4010':reflected((.068e-4,0.,0.),(5,5))}
    w=10*2*3.1415926535;actuators=ET.SubElement(root,'actuator');motor_records={}
    for joint in root.findall('.//joint'):
        name=joint.get('name')
        if name is None:continue
        if any(v in name for v in ['hip_pitch','hip_yaw','waist_yaw']):key='7520_14';effort=88.;speed=32.;factor=1
        elif any(v in name for v in ['hip_roll','knee']):key='7520_22';effort=139.;speed=20.;factor=1
        elif any(v in name for v in ['wrist_pitch','wrist_yaw']):key='4010';effort=5.;speed=22.;factor=1
        elif any(v in name for v in ['waist_pitch','waist_roll','ankle']):key='5020';effort=50.;speed=37.;factor=2
        else:key='5020';effort=25.;speed=37.;factor=1
        inertia=arm[key]*factor;kp=inertia*w*w;kd=4*inertia*w;joint.set('armature',str(inertia))
        ET.SubElement(actuators,'position',name=name.replace('_joint','_actuator'),joint=name,kp=str(kp),kv=str(kd),forcerange=f'{-effort} {effort}',forcelimited='true')
        motor_records[name]={'armature':inertia,'kp':kp,'kd':kd,'effort_limit_nm':effort,'nominal_velocity_limit_rad_s':speed}
    ET.SubElement(root,'option',timestep='0.005',iterations='10',ls_iterations='20')
    ET.indent(tree,space='  ');tree.write(dest,encoding='utf-8',xml_declaration=True)
    model=mujoco.MjModel.from_xml_path(str(dest));original=mujoco.MjModel.from_xml_path(str(ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'))
    a=mujoco.MjData(model);b=mujoco.MjData(original)
    with np.load(ROOT/'evaluation/diagnostics/cmu90_19_temporal_free_root_v1/motion.npz',allow_pickle=False) as z:q=z['qpos_wxyz'];names=z['joint_names'].tolist()
    assert model.nq==36 and model.nv==35 and model.nu==29
    assert [model.joint(i).name for i in range(1,model.njnt)]==names
    common=sorted({model.body(i).name for i in range(1,model.nbody)}&{original.body(i).name for i in range(1,original.nbody)})
    err=0.;rotation_error=0.;contact_min=np.inf;contacts=0;coupled=[];limit_difference={}
    for name in names:
        old=original.joint(name).range.copy();new=model.joint(name).range.copy()
        if not np.array_equal(old,new):limit_difference[name]={'gmr_range_rad':old.tolist(),'training_range_rad':new.tolist()}
    for i,pose in enumerate(q):
        a.qpos[:]=pose;b.qpos[:]=pose;mujoco.mj_forward(model,a);mujoco.mj_forward(original,b)
        for name in common:
            ia=model.body(name).id;ib=original.body(name).id;err=max(err,float(np.abs(a.xpos[ia]-b.xpos[ib]).max()));rotation_error=max(rotation_error,float(np.abs(a.xmat[ia]-b.xmat[ib]).max()))
        violation=np.maximum(np.maximum(model.tendon_range[:,0]-a.ten_length,a.ten_length-model.tendon_range[:,1]),0)
        if violation.max()>1e-6:coupled.append({'output_frame':i,'max_coupled_ankle_violation':float(violation.max())})
        for c in a.contact:
            if c.dist<-.001:contacts+=1;contact_min=min(contact_min,float(c.dist))
    assert err<1e-8 and rotation_error<1e-8
    report={'status':'training_model_structure_verified_not_motion_approval','upstream':meta,'code_sha256':sha(__file__),'upstream_xml_sha256':sha(raw),'derived_xml_sha256':sha(dest),'mesh_files':verified,
        'common_bodies':common,'common_body_fk_max_abs_difference_m':err,'common_body_rotation_matrix_max_difference':rotation_error,'checked_frames':len(q),
        'joint_names':names,'range_differences':limit_difference,'coupled_ankle_constraint_count':int(model.ntendon),'old_candidate_coupled_ankle_violations':coupled,
        'old_candidate_contacts_below_minus1mm_count':contacts,'old_candidate_min_contact_m':contact_min if contacts else None,
        'actuators':motor_records,'soft_joint_limit_factor':.9,'training_step_s':.02,'physics_step_s':.005,
        'limitations':['Nominal local plane; no training randomization or environment installation','Position actuators reproduce stated gain/armature/effort parameters; no policy or training run','Virtual fixed frames and equivalent visual hand relocation only; original XML preserved']}
    (out/'model_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'fk_max_difference_m':err,'range_difference_count':len(limit_difference),'coupled_ankle_violation_frames':len(coupled),'minimum_contact_m':report['old_candidate_min_contact_m'],'model':str(dest)},indent=2))


if __name__=='__main__':main()
