"""Read-only full-clip comparison for paper parameter trials; no admission shortcut."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,mujoco
from motion_pipeline.plane_geometry import PlaneGeometry


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    r=json.loads((a.run/'report.json').read_text(encoding='utf-8'))
    with np.load(a.run/'trace.npz',allow_pickle=False) as z:q=z['qpos_wxyz'];times=z['timestamps_s'];target=z['scaled_target_positions_m'];tn=z['scaled_target_names'].tolist();fk=z['robot_positions_m'];bn=z['robot_body_names'].tolist();names=z['robot_joint_names'].tolist()
    m=mujoco.MjModel.from_xml_path(str(ROOT/r['config']['robot_model']));d=mujoco.MjData(m);plane=PlaneGeometry(m);rows=[];minheight=np.inf;collisions=0
    for i,pose in enumerate(q):
        d.qpos[:]=pose;mujoco.mj_forward(m,d);height=min(plane.lowest(d,g)[0] for g in plane.geoms);minheight=min(minheight,height)
        bad=[c for c in d.contact if c.dist<-.001 and 0 not in m.geom_bodyid[np.array(c.geom,dtype=int)]];collisions+=bool(bad)
        rows.append({'frame':i,'time_s':float(times[i]),'minimum_mesh_and_physical_height_m':height,'configured_self_collision':bool(bad)})
    dt=float(np.median(np.diff(times)));step=np.degrees(np.abs(np.diff(q[:,7:],axis=0)));i,j=np.unravel_index(step.argmax(),step.shape);wrists={}
    for side in ['left','right']:
        v=np.linalg.norm(fk[:,bn.index(side+'_wrist_yaw_link')]-target[:,tn.index(side+'_wrist')],axis=1);wrists[side]={'mean_m':float(v.mean()),'max_m':float(v.max())}
    report={'status':'read_only_quality_not_training_acceptance','training_eligible':False,'run':str(a.run),'report_sha256':sha(a.run/'report.json'),'motion_sha256':sha(a.run/'robot_motion.npz'),'code_sha256':sha(__file__),'frames':len(q),'fps':1/dt,'max_joint_step_deg':float(step.max()),'peak_joint':names[j],'peak_pair':[int(i),int(i+1)],'peak_time_s':float(times[i]),'intervals_over_30deg':int((step>30).any(axis=1).sum()),'max_joint_speed_rad_s':float(np.abs(np.diff(q[:,7:],axis=0)).max()/dt),'minimum_mesh_and_physical_height_m':minheight,'frames_penetration_over_1mm':sum(x['minimum_mesh_and_physical_height_m']<-.001 for x in rows),'configured_self_collision_frames':collisions,'wrist_tracking':wrists,'minimal_additional_global_lift_m':max(0.,-minheight),'limitations':['Review triggers are not universal trainability thresholds','A global lift does not repair self collisions, joint spikes or support relationships','No dynamic or trained policy tracking proof']}
    (a.output/'report.json').write_text(json.dumps(report,indent=2))
    with (a.output/'frames.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
