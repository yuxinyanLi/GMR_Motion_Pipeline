"""Compare actual material-point support motion to source marker hypotheses.

No contact labels are inferred from a low robot surface alone. Source selection,
anchor construction and the unverified sticking-contact assumption are explicit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import mujoco
import numpy as np
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.trajectory_rates import generalized_rates


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(reference,plan,model):
    with np.load(reference,allow_pickle=False) as z:
        assert float(z['fps'][0])==50
        q=np.c_[z['root_pos_w'],z['root_quat_w'],z['joint_pos']].astype(float)
        assert z['joint_names'].tolist()==[model.joint(i).name for i in range(1,model.njnt)]
    assert len(q)==len(plan['source_frame_indices'])
    data=mujoco.MjData(model);plane=PlaneGeometry(model);velocity,_=generalized_rates(q,.02)
    result=[];csv=[]
    for bout in plan['bouts']:
        body=model.body(bout['body']).id;local=np.asarray(bout['local_point_m']);start,end=bout['frames']
        tasks={t['frame']:t for t in plan['tasks'] if t['body']==bout['body'] and start<=t['frame']<=end}
        geoms=[g for g in plane.geoms if model.geom_bodyid[g]==body and (model.geom_contype[g] or model.geom_conaffinity[g])]
        rows=[]
        for i in range(start,end+1):
            data.qpos[:]=q[i];mujoco.mj_forward(model,data)
            point=data.xpos[body]+data.xmat[body].reshape(3,3)@local
            jp=np.zeros((3,model.nv));mujoco.mj_jac(model,data,jp,None,point,body)
            speed=np.linalg.norm((jp@velocity[i])[:2]);height=min(plane.lowest(data,g)[0] for g in geoms)
            error=point-np.asarray(tasks[i]['target_world_m'])
            rows.append([i/50,speed,point[2],height,np.linalg.norm(error[:2]),np.linalg.norm(error)])
        rows=np.array(rows);csv.extend([[body,*r] for r in rows])
        core=np.arange(len(rows));core=core[3:-3] if len(core)>8 else core
        core_rows=rows[core]
        result.append(dict(body=bout['body'],time_s=bout['time_s'],samples=len(rows),
            point_horizontal_speed_median_m_s=float(np.median(core_rows[:,1])),
            point_horizontal_speed_p95_m_s=float(np.percentile(core_rows[:,1],95)),
            point_horizontal_speed_max_m_s=float(core_rows[:,1].max()),
            point_height_median_m=float(np.median(core_rows[:,2])),
            point_height_max_m=float(core_rows[:,2].max()),
            physical_surface_height_max_m=float(core_rows[:,3].max()),
            horizontal_anchor_error_rms_m=float(np.sqrt(np.mean(core_rows[:,4]**2))),
            all_frame_horizontal_speed_p95_m_s=float(np.percentile(rows[:,1],95)),
            note='Core excludes three edge samples for transition review; all-frame CSV and p95 retained'))
    return dict(reference=reference.relative_to(ROOT).as_posix(),sha256=sha(reference),bouts=result),csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anchors',type=Path,required=True)
    parser.add_argument('--reference',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    plan=json.loads(args.anchors.read_text('utf-8'));xml=ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml'
    assert plan['model_sha256']==sha(xml) and plan['source_sha256']==sha(ROOT/plan['source'])
    model=mujoco.MjModel.from_xml_path(str(xml));results=[]
    for i,path in enumerate(args.reference):
        report,rows=audit(path.resolve(),plan,model);results.append(report)
        np.savetxt(args.output/f'motion_{i}_points.csv',np.array(rows),delimiter=',',header='body_id,time_s,material_horizontal_speed_m_s,material_height_m,lowest_surface_height_m,anchor_xy_error_m,anchor_xyz_error_m',comments='')
    report=dict(anchors_sha256=sha(args.anchors),model_sha256=sha(xml),results=results,
        limitations=['Optical low/slow markers are support hypotheses, not measured forces.',
            'Anchor material points and world targets are hypotheses; sticking validity requires source/robot pose review.',
            'Core statistics do not remove edge frames from exported motions or all-frame evidence.'])
    (args.output/'producer.py').write_bytes(Path(__file__).read_bytes())
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
