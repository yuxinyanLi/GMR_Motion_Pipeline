"""Infer each motion's slow/low hand marker phases and isolate scale drift.

Produces experimental target offsets only. Markers are not wrist joint centres;
phase evidence and target-level metrics remain separate from robot acceptance.
"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'third_party/GMR'))
import numpy as np
from motion_pipeline.support_target_correction import phase_correction


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--trace',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    r=json.loads((args.parent/'report.json').read_text(encoding='utf-8'));source=Path(r['source_path']);assert sha(source)==r['source']['sha256']
    mapping=args.parent/'mapping.json';mapping=mapping if mapping.exists() else ROOT/r['config']['ik_config'];m=json.loads(mapping.read_text())
    trace=args.trace or args.parent/'trace.npz'
    with np.load(trace) as z:times=z['timestamps_s'];positions=z['human_positions_m'];names=z['human_joint_names'].tolist()
    with np.load(source,allow_pickle=False) as z:markers=z['markers'];labels=z['labels'].tolist();fps=float(z['mocap_frame_rate'])
    phases={};corrections={};details=[];ratio=r['human_adapter']['height_proxy_m']/m['human_height_assumption'];root_scale=m['human_scale_table']['pelvis']*ratio
    for side,prefix in [('left','L'),('right','R')]:
        candidates=[]
        for suffix in ['FIN','IWR','OWR']:
            label=prefix+suffix
            if label not in labels:continue
            pos=markers[:,labels.index(label)];speed=np.linalg.norm(np.gradient(pos[:,:2],1/fps,axis=0),axis=1);ids=np.flatnonzero((pos[:,2]<.08)&(speed<.25))
            for segment in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
                if len(segment)<int(np.ceil(fps/12)):continue
                if np.linalg.norm(pos[segment,:2]-np.median(pos[segment,:2],axis=0),axis=1).max()>.03:continue
                candidates.append((segment,label))
        used=set();selected=[]
        for segment,label in sorted(candidates,key=lambda x:-len(x[0])):
            available=np.array([i for i in segment if int(i) not in used],dtype=int)
            for part in np.split(available,np.flatnonzero(np.diff(available)>1)+1):
                if len(part)<int(np.ceil(fps/12)):continue
                start,end=float(part[0]/fps),float(part[-1]/fps)
                if start>times[-1]:continue
                end=min(end,float(times[-1]));selected.append([start,end]);used.update(map(int,part));details.append({'body':side+'_wrist_yaw_link','marker':label,'start_s':start,'end_s':end,'status':'kinematically_inferred_not_reviewed'})
        body=side+'_wrist_yaw_link';difference=root_scale-m['human_scale_table'][side+'_wrist']*ratio
        correction=phase_correction(times,positions[:,names.index('pelvis')],selected,difference);corrections[body]=correction.tolist();phases[body]=selected
    args.output.mkdir(parents=True,exist_ok=False)
    report={'status':'experimental_support_target_offsets_not_training_approval','training_eligible':False,'source_sha256':sha(source),'trace_sha256':sha(trace),'mapping_sha256':sha(mapping),'parent':str(args.parent),'human_trace':str(trace),'code_sha256':sha(__file__),'module_sha256':sha(ROOT/'motion_pipeline/support_target_correction.py'),'timestamps_s':times.tolist(),'corrections_m':corrections,'phases':details,'parameters':{'height_m':.08,'xy_speed_m_s':.25,'minimum_duration_s':1/12,'radius_m':.03,'ramp_s':.08,'policy':'Remove XY root-scale difference accumulated since each inferred phase start; smooth onset and release; additive overlapping tails'},'limitations':['No measured force or approved support labels','Wrist and marker positions are different','Arm reach and robot dynamics must be independently verified']}
    (args.output/'targets.json').write_text(json.dumps(report,indent=2));print(json.dumps({'phases':len(details),'by_body':{b:{'phases':len(phases[b]),'max_offset_cm':float(np.linalg.norm(np.array(corrections[b])[:,:2],axis=1).max()*100)} for b in corrections}},indent=2))


if __name__=='__main__':main()
