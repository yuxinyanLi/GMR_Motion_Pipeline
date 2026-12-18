"""Independent optical-marker support/flight hypotheses for each K1 source."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
ROOT=Path(__file__).resolve().parents[1]


def runs(flag,minimum):
    ids=np.flatnonzero(flag)
    return [g for g in np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(g)>=minimum]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'producer.py').write_bytes(Path(__file__).read_bytes())
    for clip,cat,version in [('90_19','01_run_up_backflip','run_20261217_k1_forcefit90_v3'),('85_14','06_multiple_backflips','run_20261218_k1_forcefit85_v4')]:
        base=ROOT/'projects'/cat/'outputs/booster_k1'/('cmu_'+clip)
        original=json.loads((base/'run_20261217_k1_pair_baseline_v1/report.json').read_text('utf-8'));source=ROOT/original['source_human']
        seed=base/version/'robot_motion.npz'
        with np.load(seed,allow_pickle=False) as z:indices=z['source_frame_indices'];times=z['timestamps_s']
        with np.load(source,allow_pickle=False) as z:raw=z['markers'];labels=z['labels'].tolist()
        positions=np.stack([np.stack([np.interp(indices,np.arange(len(raw)),raw[:,j,k]) for k in range(3)],axis=1) for j in range(len(labels))],axis=1)
        masks={}
        for side,prefix in [('left','L'),('right','R')]:
            foot=np.zeros(len(times),dtype=bool)
            for suffix in ['HEE','TOE','MT5']:
                xyz=positions[:,labels.index(prefix+suffix)];speed=median_filter(abs(np.gradient(xyz[:,2],.02)),size=3,mode='nearest')
                foot|=(xyz[:,2]>=-.02)&(xyz[:,2]<=.07)&(speed<=.5)
            fin=positions[:,labels.index(prefix+'FIN')];wrist=positions[:,labels.index(prefix+'OWR')]
            speed=median_filter(abs(np.gradient(fin[:,2],.02)),size=3,mode='nearest')
            hand=(fin[:,2]>=-.02)&(fin[:,2]<=.075)&(wrist[:,2]<=.14)&(speed<=.5)
            for kind,flag in [('foot',foot),('hand',hand)]:
                mask=np.zeros(len(times),dtype=bool)
                for g in runs(flag,3):mask[g]=True
                masks[side+('_foot_link' if kind=='foot' else '_hand_link')]=mask
        support=np.logical_or.reduce(list(masks.values()));air=np.zeros(len(times),dtype=bool)
        for g in runs((positions[:,:,2].min(axis=1)>.1)&~support,5):air[g[1:-1]]=True
        result=dict(robot='booster_k1',motion_id='cmu:'+clip,seed=str(seed.relative_to(ROOT)),seed_sha256=hashlib.sha256(seed.read_bytes()).hexdigest(),
            source=source.relative_to(ROOT).as_posix(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            source_frame_indices=indices.tolist(),support_frames={b:np.where(mask)[0].tolist() for b,mask in masks.items()},
            flight_frames=np.where(air)[0].tolist(),counts={b:int(mask.sum()) for b,mask in masks.items()},
            parameters=dict(foot_marker_height_max_m=.07,hand_finger_height_max_m=.075,outer_wrist_height_max_m=.14,normal_speed_max_m_s=.5,minimum_support_samples=3,minimum_air_samples=5),
            status='Source-specific marker hypotheses, not measured force labels; no G1 timings copied',
            conventions='metres; raw optical markers linearly sampled at exact120->50Hz source indices; world Z normal; moving height support, not static XY anchors')
        (a.output/('cmu_'+clip+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(clip,json.dumps({'support_counts':result['counts'],'flight_frames':len(result['flight_frames'])}),flush=True)


if __name__=='__main__':main()
