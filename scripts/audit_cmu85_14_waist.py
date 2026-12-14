"""Audit waist jitter and necessary effort using a hash-bound contact screen."""
import argparse,csv,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from scipy.signal import welch
from motion_pipeline.trajectory_rates import generalized_rates

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--screen',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,args.output/'producer.py')
    xml=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml'
    sr=json.loads((args.screen/'report.json').read_text(encoding='utf-8'))
    assert sr['motion_sha256']==sha(args.motion) and sr['model_sha256']==sha(xml)
    with np.load(args.motion,allow_pickle=False) as z:q=z['qpos_wxyz'].astype(float);times=z['timestamps_s'];indices=z['source_frame_indices'];names=z['joint_names'].tolist() if 'joint_names' in z else None
    m=mujoco.MjModel.from_xml_path(str(xml));d=mujoco.MjData(m);dt=float(np.median(np.diff(times)))
    assert np.allclose(np.diff(times),dt)
    jnames=['waist_yaw_joint','waist_roll_joint','waist_pitch_joint'];dofs=[];qids=[];limits=[]
    for name in jnames:
        joint=m.joint(name).id;dofs.append(int(m.jnt_dofadr[joint]));qids.append(int(m.jnt_qposadr[joint]))
        act=next(i for i in range(m.nu) if m.actuator_trnid[i,0]==joint)
        limits.append(float(max(abs(m.actuator_forcerange[act]))*abs(m.actuator_gear[act,0])))
    limits=np.array(limits);v,a=generalized_rates(q,dt);effort=[];gravity=[]
    contacts=list(csv.DictReader((args.screen/'frames.csv').open(encoding='utf-8-sig')))
    assert len(contacts)==len(q)
    foot_only=np.array([bool(r['candidate_contact_bodies']) and all('ankle_roll_link' in b for b in r['candidate_contact_bodies'].split(';')) for r in contacts])
    rows=[]
    for i in range(len(q)):
        d.qpos[:]=q[i];d.qvel[:]=v[i];mujoco.mj_forward(m,d);inertia=np.zeros(m.nv);mujoco.mj_mulM(m,d,inertia,a[i])
        tau=(inertia+d.qfrc_bias-d.qfrc_passive)[dofs].copy();effort.append(tau)
        d.qvel[:]=0;mujoco.mj_forward(m,d);gravity.append((d.qfrc_bias-d.qfrc_passive)[dofs].copy())
        row={'frame':i,'time_s':float(times[i]),'source_frame_index':float(indices[i]),'foot_only_candidate_support':bool(foot_only[i]),'max_waist_required_effort_fraction':float((abs(tau)/limits).max())}
        for j,name in enumerate(jnames):row[name+'_required_nm']=float(tau[j]);row[name+'_position_rad']=float(q[i,qids[j]])
        rows.append(row)
    effort=np.array(effort);ratio=abs(effort)/limits;waist=q[:,qids]
    jerk=np.diff(waist,n=3,axis=0)/dt**3
    freq,power=welch(waist,fs=1/dt,axis=0,nperseg=min(256,len(q)))
    high=power[freq>=6].sum(axis=0)/np.maximum(power.sum(axis=0),1e-30)
    with (args.output/'frames.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(args.output/'effort.npz',required_nm=effort,gravity_nm=np.array(gravity),nominal_limits_nm=limits,foot_only_candidate_support=foot_only,timestamps_s=times,source_frame_indices=indices)
    over=foot_only&(ratio.max(axis=1)>1.00001)
    report={'status':'waist_necessary_effort_and_temporal_audit_not_policy_test','motion_sha256':sha(args.motion),'model_sha256':sha(xml),'screen_sha256':sha(args.screen/'report.json'),'code_sha256':sha(args.output/'producer.py'),
        'frames':len(q),'fps':1/dt,'joint_names':jnames,'nominal_limits_nm':limits.tolist(),'waist_jerk_rms_rad_s3':np.sqrt(np.mean(jerk**2,axis=0)).tolist(),'waist_velocity_max_rad_s':abs(np.diff(waist,axis=0)/dt).max(axis=0).tolist(),'waist_acceleration_max_rad_s2':abs(np.diff(waist,n=2,axis=0)/dt**2).max(axis=0).tolist(),'waist_high_frequency_power_fraction_over6hz':high.tolist(),
        'foot_only_frames':int(foot_only.sum()),'foot_only_waist_effort_fraction_max':float(ratio[foot_only].max()) if foot_only.any() else None,'foot_only_waist_effort_fraction_p95':float(np.percentile(ratio[foot_only].max(axis=1),95)) if foot_only.any() else None,'foot_only_waist_overlimit_frames':int(over.sum()),'overlimit_source_indices':indices[over].tolist(),
        'limitations':['Necessary effort is directly interpretable only for selected foot-only candidate contacts, not arbitrary upper-body contact poses','Candidate contacts are proximity hypotheses; this is not forward dynamics','Jerk and spectral power are comparison metrics, not universal admission thresholds']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k not in ['overlimit_source_indices','limitations']},indent=2))

if __name__=='__main__':main()
