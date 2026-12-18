"""K1 nominal offline force-fit screen on actual float32 references; not control."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from motion_pipeline.force_fit_residual import ForceFitResidual
from motion_pipeline.plane_geometry import PlaneGeometry


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--index',type=Path);p.add_argument('--motion',type=Path,action='append')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if bool(a.index)==bool(a.motion):raise ValueError('Provide an index or explicit raw motions')
    a.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__,a.output/'producer.py')
    shutil.copyfile(ROOT/'motion_pipeline/force_fit_residual.py',a.output/'force_fit_residual.py')
    shutil.copyfile(ROOT/'motion_pipeline/trajectory_rates.py',a.output/'trajectory_rates.py')
    xml=ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml'
    m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m);plane=PlaneGeometry(m)
    mujoco.mj_forward(m,d);standing=m.qpos0.copy();standing[2]+=.002-min(plane.lowest(d,g)[0] for g in plane.geoms)
    fitter=ForceFitResidual(m,None,.02,[],weight=1.,margin=.015)
    assert np.all(fitter.effort>0) and m.nu==22 and m.nv==28
    residual,points,forces=fitter.project(np.tile(standing,(3,1)),1)
    static=dict(max_normalized_residual_component=float(abs(residual).max()),
        normal_force_over_bw=float(forces[:,2].sum()/fitter.bw),candidate_contacts=len(points))
    assert static['max_normalized_residual_component']<1e-3 and abs(static['normal_force_over_bw']-1)<.001,static
    results=[]
    if a.index:items=json.loads(a.index.read_text('utf-8'))['references']
    else:
        import re
        items=[]
        for path in a.motion:
            match=re.search(r'cmu_(\d+_\d+)',path.as_posix())
            if match:motion_id='cmu:'+match.group(1)
            else:
                metadata=json.loads((path.parent/'report.json').read_text('utf-8'));motion_id=metadata.get('motion_id')
                if not motion_id:raise ValueError('Motion ID missing from path and adjacent report: '+str(path))
            items.append(dict(reference=path.resolve().relative_to(ROOT).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),motion_id=motion_id))
    for number,item in enumerate(items):
        path=ROOT/item['reference'];digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==item['sha256']
        with np.load(path,allow_pickle=False) as z:
            assert z['joint_names'].tolist()==[m.joint(i).name for i in range(1,m.njnt)]
            if 'qpos_wxyz' in z:
                q=z['qpos_wxyz'].astype(float);assert np.allclose(np.diff(z['timestamps_s']),.02)
            else:q=np.c_[z['root_pos_w'],z['root_quat_w'],z['joint_pos']].astype(float)
        values=[]
        for i in range(len(q)):
            lo=min(max(i-1,0),len(q)-3);r,points,forces=fitter.project(q[lo:lo+3],i-lo)
            values.append([i/50,float(abs(r).max()),float(np.linalg.norm(r[:3])),len(points)])
        values=np.array(values);peak=int(np.argmax(values[:,1]));name=item['motion_id'].replace(':','_')+'_'+str(number)
        np.savetxt(a.output/(name+'_frames.csv'),values,delimiter=',',header='time_s,max_normalized_residual_component,root_force_residual_over_bw,candidate_contact_count',comments='')
        results.append(dict(motion_id=item['motion_id'],reference=item['reference'],sha256=digest,
            frames=len(q),all_frames_solved=True,contact_query_margin_m=.015,
            component_median=float(np.median(values[:,1])),component_p95=float(np.percentile(values[:,1],95)),
            component_peak=float(values[peak,1]),component_peak_time_s=float(values[peak,0]),
            root_force_residual_peak_over_bw=float(values[:,2].max()),no_candidate_contact_frames=int(np.sum(values[:,3]==0)),
            limitations='Candidate contact and nominal XML motor-force bounds, not measured forces, calibrated training criteria, closed-loop tracking or hardware proof'))
    report=dict(robot='booster_k1',static_control=static,model_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),
        actuator_forcerange=m.actuator_forcerange.tolist(),results=results,training_started=False,
        rate_policy='three-point acceleration; adjacent SO3 angular differences',
        projection_diagnostics=fitter.diagnostics)
    (a.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
