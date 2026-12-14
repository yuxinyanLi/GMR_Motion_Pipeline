"""Infer moving height-support hypotheses separately from static XY anchors.

Low source markers with small normal speed suggest support even while sliding
in XY. These are hypotheses, not measured forces. Raw pose/data are unchanged.
"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
from scipy.ndimage import median_filter


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def runs(flag,minimum):
    ids=np.flatnonzero(flag)
    return [g for g in np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(g)>=minimum]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--seed',type=Path,required=True);p.add_argument('--static-anchors',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    r=json.loads((a.parent/'report.json').read_text(encoding='utf-8'));source=Path(r['source_path']);old=json.loads(a.static_anchors.read_text(encoding='utf-8'));assert old['source_sha256']==sha(source)==r['source']['sha256']
    with np.load(a.seed,allow_pickle=False) as z:indices=z['source_frame_indices'];times=z['timestamps_s']
    dt=float(np.median(np.diff(times)));assert np.allclose(np.diff(times),dt)
    with np.load(source,allow_pickle=False) as z:raw=z['markers'];names=z['labels'].tolist()
    assert indices.min()>=0 and indices.max()<=len(raw)-1
    positions=np.stack([np.stack([np.interp(indices,np.arange(len(raw)),raw[:,j,k]) for k in range(3)],axis=1) for j in range(len(names))],axis=1)
    masks={};anchors=[]
    for side,prefix in [('left','L'),('right','R')]:
        foot=np.zeros(len(indices),dtype=bool)
        for suffix in ['HEE','TOE','MT5']:
            point=positions[:,names.index(prefix+suffix)];speed=median_filter(np.abs(np.gradient(point[:,2],dt)),size=3,mode='nearest')
            foot|=(point[:,2]>=-.02)&(point[:,2]<=.07)&(speed<=.5)
        finger=positions[:,names.index(prefix+'FIN')];wrist=positions[:,names.index(prefix+'OWR')]
        normal_speed=median_filter(np.abs(np.gradient(finger[:,2],dt)),size=3,mode='nearest')
        hand=(finger[:,2]>=-.02)&(finger[:,2]<=.075)&(wrist[:,2]<=.14)&(normal_speed<=.5)
        for kind,flag in [('foot',foot),('hand',hand)]:
            mask=np.zeros(len(indices),dtype=bool)
            for group in runs(flag,3):mask[group]=True
            body=side+('_ankle_roll_link' if kind=='foot' else '_rubber_hand');masks[body]=mask
            for group in runs(mask,3):anchors.append({'body':body,'kind':kind,'start_output_frame':int(group[0]),'end_output_frame':int(group[-1]),'start_time_s':float(times[group[0]]),'end_time_s':float(times[group[-1]]),'height_only':True,'status':'source_height_normal_speed_support_hypothesis','source_marker':prefix+('HEE/TOE/MT5' if kind=='foot' else 'FIN+OWR')})
    static_retained=0
    for anchor in old['anchors']:
        old_fps=float(old.get('fps',60));begin=anchor.get('start_time_s',anchor['start_output_frame']/old_fps);end=anchor.get('end_time_s',anchor['end_output_frame']/old_fps)
        original=(times>=begin-1e-8)&(times<=end+1e-8)
        for group in runs(original&masks[anchor['body']],3):
            item=dict(anchor,start_output_frame=int(group[0]),end_output_frame=int(group[-1]),start_time_s=float(times[group[0]]),end_time_s=float(times[group[-1]]));anchors.append(item);static_retained+=1
    support=np.logical_or.reduce(list(masks.values()));minimum=positions[:,:,2].min(axis=1);air=np.zeros(len(indices),dtype=bool)
    for group in runs((minimum>.10)&~support,5):air[group[1:-1]]=True
    result={'status':'source_conditioned_support_and_flight_hypotheses_not_measured_contacts','source_sha256':sha(source),'seed_sha256':sha(a.seed),'code_sha256':sha(__file__),'static_anchor_sha256':sha(a.static_anchors),
        'source_motion_id':r['source']['motion_id'],'fps':1/dt,'source_frame_indices':indices.tolist(),'anchors':anchors,'source_flight_frames':np.flatnonzero(air).tolist(),
        'parameters':{'foot_marker_height_max_m':.07,'hand_finger_height_max_m':.075,'hand_outer_wrist_height_max_m':.14,'normal_speed_max_m_s':.5,'minimum_support_frames':3,'source_air_all41_marker_min_height_m':.10,'minimum_air_frames':5,'air_trim_edge_frames':1},
        'counts':{'height_only_phases':sum(x.get('height_only',False) for x in anchors),'retained_static_phases':static_retained,'support_samples':int(support.sum()),'source_air_samples':int(air.sum()),'support_samples_per_body':{b:int(v.sum()) for b,v in masks.items()}},
        'conventions':{'length':'m','time':'relative source seconds on the recorded output grid; explicit interval seconds','normal_axis':'source world Z','marker_sampling':'Linear sampling of measured optical marker observations only; human FK is computed independently from local rotations'},
        'limitations':['Low height/normal speed does not prove load-bearing; manual/source-image confirmation remains pending.','Moving height support does not lock XY or invent a fixed material point.','Only hand/foot supports are modelled; other breakdance contacts require separate review.','No source pose, marker array or robot model modified.']}
    (a.output/'anchors.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result['counts'],indent=2))


if __name__=='__main__':main()
