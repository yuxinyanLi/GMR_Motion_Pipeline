"""Verify a single-factor IK comparison and quantify velocity/pose tradeoffs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT=Path(__file__).resolve().parents[1]


def read_run(path):
    report=json.loads((path/'report.json').read_text(encoding='utf-8'))
    with np.load(path/'trace.npz',allow_pickle=False) as z:
        trace={k:z[k].copy() for k in z.files}
    with (path/'mapping_errors.csv').open(encoding='utf-8-sig',newline='') as f:
        residuals=list(csv.DictReader(f))
    key=report['ik_config_path']
    original=PROJECT/key
    expected=next(v for k,v in report['input_hashes'].items() if k.replace('\\','/')==key)
    if hashlib.sha256(original.read_bytes()).hexdigest()!=expected:
        raise ValueError('Mapping changed since the run')
    return report,trace,residuals,json.loads(original.read_text(encoding='utf-8'))


def differences(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        if a.keys()!=b.keys():raise ValueError('Mapping keys differ')
        return [d for k in a for d in differences(a[k],b[k],f'{path}/{k}')]
    if isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):raise ValueError('Mapping lengths differ')
        return [d for i in range(len(a)) for d in differences(a[i],b[i],f'{path}/{i}')]
    return [] if a==b else [{'path':path,'baseline':a,'treatment':b}]


def metrics(report,z,rows,model):
    q=z['qpos_wxyz'];t=z['timestamps_s'];v=np.diff(q[:,7:],axis=0)/np.diff(t)[:,None]
    names=list(z['robot_joint_names']);j=names.index('right_wrist_yaw_joint')
    wrist_indices=[i for i,n in enumerate(names) if n.startswith('right_wrist_')]
    selected=[r for r in rows if r['table']=='ik_match_table2' and r['robot_body']=='right_wrist_yaw_link']
    pos=np.array([float(r['position_error_m']) for r in selected])
    ori=np.array([float(r['orientation_error_deg']) for r in selected])
    body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'right_wrist_yaw_link')
    data=mujoco.MjData(model);rotations=[]
    for frame in q:
        data.qpos[:]=frame;mujoco.mj_forward(model,data);rotations.append(data.xmat[body].reshape(3,3).copy())
    rotations=Rotation.from_matrix(np.stack(rotations))
    speed=(rotations[:-1].inv()*rotations[1:]).magnitude()/np.diff(t)
    result={'right_wrist_yaw_peak_rad_s':float(abs(v[:,j]).max()),
        'right_wrist_all_joints_peak_rad_s':float(abs(v[:,wrist_indices]).max()),
        'right_wrist_body_angular_speed_peak_rad_s':float(speed.max()),
        'left_wrist_yaw_peak_rad_s':float(abs(v[:,names.index('left_wrist_yaw_joint')]).max()),
        'all_joints_peak_rad_s':float(abs(v).max()),
        'right_wrist_position_mean_m':float(pos.mean()),'right_wrist_position_p95_m':float(np.percentile(pos,95)),
        'right_wrist_orientation_mean_deg':float(ori.mean()),'right_wrist_orientation_p95_deg':float(np.percentile(ori,95)),
        'right_wrist_orientation_max_deg':float(ori.max()),
        'all_body_position_mean_m':report['metrics']['position_residual_mean_m'],
        'max_joint_limit_violation_rad':report['metrics']['max_joint_limit_violation_rad'],
        'right_ankle_pitch_peak_rad_s':float(abs(v[:,names.index('right_ankle_pitch_joint')]).max())}
    return result,v[:,j],pos,ori


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path);p.add_argument('treatment',type=Path)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rb,zb,eb,mb=read_run(a.baseline);rt,zt,et,mt=read_run(a.treatment)
    keys=('motion_id','robot','target_fps','sampling','body_batch_size','hand_face_policy',
          'height_policy','solver','damping','use_velocity_limit','offset_to_ground')
    assert all(rb['config'][k]==rt['config'][k] for k in keys),'Computational settings differ'
    assert rb['source']['sha256']==rt['source']['sha256']
    assert rb['environment']==rt['environment'] and rb['gmr_commit']==rt['gmr_commit']
    def fixed_hashes(r):
        return {k.replace('\\','/'):v for k,v in r['input_hashes'].items()
                if not k.replace('\\','/').startswith(('configs/experiments/','configs/retargeting/'))}
    assert fixed_hashes(rb)==fixed_hashes(rt),'Code/model hashes differ'
    for key in ('timestamps_s','source_frame_indices','human_positions_m','human_quaternions_wxyz',
                'human_joint_names','scaled_target_positions_m','scaled_target_names','robot_joint_names'):
        assert np.array_equal(zb[key],zt[key]),f'Input trace differs: {key}'
    diff=differences(mb,mt)
    assert len(diff)==2
    for d in diff:
        assert d['path'] in ('/ik_match_table1/right_wrist_yaw_link/2','/ik_match_table2/right_wrist_yaw_link/2')
        assert np.isclose(d['treatment'],d['baseline']*.1)
    with np.load(a.reference/'trace.npz',allow_pickle=False) as ref:
        assert np.array_equal(ref['source_frame_indices'],zb['source_frame_indices'])
        reproduction_error=float(np.abs(ref['qpos_wxyz']-zb['qpos_wxyz']).max())
    assert reproduction_error<1e-8,'New baseline did not reproduce original'
    model=mujoco.MjModel.from_xml_path(str(PROJECT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'))
    b,vb,pb,ob=metrics(rb,zb,eb,model);t,vt,pt,ot=metrics(rt,zt,et,model)
    old_peak=int(abs(vb).argmax())
    event={'output_frames':[old_peak,old_peak+1],
        'source_frames':[int(zb['source_frame_indices'][old_peak]),int(zb['source_frame_indices'][old_peak+1])],
        'baseline_yaw_velocity_rad_s':float(vb[old_peak]),'treatment_yaw_velocity_rad_s':float(vt[old_peak])}
    result={'status':'paired_control_verified','factor':'right-wrist orientation residual costs scaled by 0.1 in both IK stages',
        'comparison_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'input_trace_sha256':{str(path):hashlib.sha256((path/'trace.npz').read_bytes()).hexdigest() for path in (a.baseline,a.treatment)},
        'mapping_changes':diff,'baseline_run':str(a.baseline),'treatment_run':str(a.treatment),
        'reference_qpos_max_abs_difference':reproduction_error,'identical_input_traces':True,
        'baseline_metrics':b,'treatment_metrics':t,
        'right_wrist_yaw_peak_reduction_percent':100*(1-t['right_wrist_yaw_peak_rad_s']/b['right_wrist_yaw_peak_rad_s']),
        'original_peak_event':event,
        'metric_definitions':{'position':'Distance from G1 wrist body origin to identical scaled/offset human target',
            'orientation':'Geodesic rotation residual against the same human target, independent of its optimization weight',
            'joint_velocity':'Unfiltered finite difference over output timestamps',
            'body_angular_speed':'Geodesic difference of robot wrist body global rotations per output timestep'},
        'limitations':['One clip and one weight level; not a general conclusion',
            'A smaller joint velocity can be accompanied by weaker orientation tracking',
            'Single joint speed is different from physical wrist-body angular speed',
            'No filtering, contact, collision, dynamics, K1 or RL tests',
            'Changing a task cost also changes its error-dependent LM contribution in Mink']}
    if a.output.exists():
        existing=json.loads((a.output/'comparison.json').read_text(encoding='utf-8'))
        if existing['baseline_run']!=str(a.baseline) or existing['treatment_run']!=str(a.treatment):
            raise ValueError('Existing comparison belongs to another pair')
    else:
        a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (a.output/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['metric','baseline','orientation_cost_x0.1'])
        w.writerows([k,b[k],t[k]] for k in b)
    with (a.output/'joint_peak_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['joint','baseline_peak_rad_s','treatment_peak_rad_s'])
        peaks=[]
        for trace in (zb,zt):
            speeds=np.diff(trace['qpos_wxyz'][:,7:],axis=0)/np.diff(trace['timestamps_s'])[:,None]
            peaks.append(abs(speeds).max(axis=0))
        w.writerows([str(name),float(peaks[0][i]),float(peaks[1][i])] for i,name in enumerate(zb['robot_joint_names']))
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    j=list(zb['robot_joint_names']).index('right_wrist_yaw_joint');times=zb['timestamps_s']
    items=[(times,zb['qpos_wxyz'][:,7+j],zt['qpos_wxyz'][:,7+j],'Right wrist yaw','Angle (rad)'),
        (times[1:],vb,vt,'Right wrist yaw finite-difference velocity','Velocity (rad/s)'),
        (times,pb*100,pt*100,'Right wrist position residual','Distance (cm)'),
        (times,ob,ot,'Right wrist orientation residual','Angle (deg)')]
    for ax,(x,y1,y2,title,ylabel) in zip(axes.flat,items):
        ax.plot(x,y1,label='Original orientation costs');ax.plot(x,y2,label='Right wrist orientation costs x0.1')
        ax.axvline(times[old_peak+1],color='gray',ls=':',alpha=.7)
        ax.set(xlabel='Source motion time (s)',ylabel=ylabel,title=title);ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('G1 paired IK control: same source/targets, only right-wrist orientation costs changed')
    fig.savefig(a.output/'comparison.png',dpi=150);plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
