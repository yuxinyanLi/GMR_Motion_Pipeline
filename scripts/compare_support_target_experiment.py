"""Matched-target A/B comparison; preserve original and corrected target errors."""
import argparse,copy,hashlib,json,sys
from contextlib import redirect_stdout
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import numpy as np,mujoco
from general_motion_retargeting import GeneralMotionRetargeting,params
from motion_pipeline.support_target_correction import load_corrections
from motion_pipeline.plane_geometry import PlaneGeometry


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--control',type=Path,required=True);p.add_argument('--corrected',type=Path,required=True);p.add_argument('--targets',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    er=json.loads((a.corrected/'report.json').read_text());cr=json.loads((a.control/'report.json').read_text());parent=ROOT/er['parent_run'];pr=json.loads((parent/'report.json').read_text(encoding='utf-8'))
    assert er['seed_sha256']==cr['seed_sha256'] and er['window_output_frames']==cr['window_output_frames'] and er['settings']==cr['settings']
    with np.load(Path(er['human_trace']) if er.get('human_trace') else parent/'trace.npz') as z:trace={k:z[k].copy() for k in z.files}
    qs={}
    for name,path in [('control',a.control/'motion.npz'),('corrected',a.corrected/'motion.npz'),('seed',Path(er['seed_path']))]:
        with np.load(path) as z:qs[name]=z['qpos_wxyz'];assert np.array_equal(z['source_frame_indices'],trace['source_frame_indices'])
    first,last=er['window_output_frames'];ids=np.arange(first,last+1);outside=np.setdiff1d(np.arange(len(trace['timestamps_s'])),ids)
    assert all(np.array_equal(q[outside],qs['seed'][outside]) for q in qs.values())
    times=trace['timestamps_s'];corr=load_corrections(a.targets,times);document=json.loads(a.targets.read_text())
    params.ROBOT_XML_DICT['unitree_g1']=ROOT/er['robot_model'];params.IK_CONFIG_DICT['smplx']['unitree_g1']=parent/'mapping.json'
    with (a.output/'setup.log').open('w') as f,redirect_stdout(f):s=GeneralMotionRetargeting(src_human='smplx',tgt_robot='unitree_g1',actual_human_height=pr['human_adapter']['height_proxy_m'],verbose=False)
    m=s.model;d=mujoco.MjData(m);plane=PlaneGeometry(m);mapping=json.loads((parent/'mapping.json').read_text());bodies=list(corr);targets={b:[] for b in bodies};paths={k:{b:[] for b in bodies} for k in qs};rotations={k:{b:[] for b in bodies} for k in qs}
    for i in ids:
        h={n:(trace['human_positions_m'][i,j].copy(),trace['human_quaternions_wxyz'][i,j].copy()) for j,n in enumerate(trace['human_joint_names'].tolist())};s.update_targets(copy.deepcopy(h),offset_to_ground=False)
        for b in bodies:targets[b].append(s.scaled_human_data[mapping['ik_match_table2'][b][0]][0])
        for name,q in qs.items():
            d.qpos[:]=q[i];mujoco.mj_forward(m,d)
            for b in bodies:bid=m.body(b).id;paths[name][b].append(d.xpos[bid].copy());rotations[name][b].append(d.xmat[bid].reshape(3,3).copy())
    result={};phase_rows=[]
    for b in bodies:
        original=np.array(targets[b]);new=original+corr[b][ids];result[b]={}
        for name in ['control','corrected']:
            pos=np.array(paths[name][b]);result[b][name]={'original_target_mean_error_m':float(np.linalg.norm(pos-original,axis=1).mean()),'corrected_target_mean_error_m':float(np.linalg.norm(pos-new,axis=1).mean())}
        for phase in [x for x in document['phases'] if x['body']==b]:
            select=np.flatnonzero((times[ids]>=phase['start_s'])&(times[ids]<=phase['end_s']))
            if len(select)<3:continue
            start=int(ids[select[0]]);d.qpos[:]=qs['seed'][start];mujoco.mj_forward(m,d);side=b.split('_')[0];group=plane.support_geoms(side+'_rubber_hand','hand');_,world=min((plane.lowest(d,g) for g in group),key=lambda x:x[0]);bid=m.body(b).id;point=d.xmat[bid].reshape(3,3).T@(world-d.xpos[bid]);row=dict(phase)
            for name in ['control','corrected']:
                pos=np.array(paths[name][b])[select];R=np.array(rotations[name][b])[select];material=pos+np.einsum('nij,j->ni',R,point);speed=np.linalg.norm(np.diff(material[:,:2],axis=0),axis=1)/np.diff(times[ids[select]])
                row[name]={'material_point_mean_xy_speed_m_s':float(speed.mean()),'material_point_xy_radius_m':float(np.linalg.norm(material[:,:2]-np.median(material[:,:2],axis=0),axis=1).max())}
            for name,pos in [('original_target',original),('corrected_target',new)]:row[name+'_xy_radius_m']=float(np.linalg.norm(pos[select,:2]-np.median(pos[select,:2],axis=0),axis=1).max())
            phase_rows.append(row)
    report={'status':'matched_window_experiment_not_training_acceptance','training_eligible':False,'control':str(a.control),'corrected':str(a.corrected),'control_motion_sha256':sha(a.control/'motion.npz'),'corrected_motion_sha256':sha(a.corrected/'motion.npz'),'targets_sha256':sha(a.targets),'code_sha256':sha(__file__),'window_frames':[first,last],'full_frames':len(times),'outside_window_bitwise_unchanged':True,'tracking':result,'phases':phase_rows,'limitations':['Kinematically inferred marker support is not a measured contact label','Fixed material point can move during rolling; metric is not a full slip certificate','Only the recorded window was optimized; full files retained']}
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({'tracking':result,'phases':phase_rows},indent=2))


if __name__=='__main__':main()
