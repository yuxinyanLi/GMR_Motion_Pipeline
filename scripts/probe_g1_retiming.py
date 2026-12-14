"""Isolate timing from pose: preserve every qpos and scale reference timestamps.

Diagnostic only. No resampling, source overwrite or training approval. A later
uniform-grid export must repeat geometry and dynamics checks independently.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('motion',type=Path);p.add_argument('--scale',type=float,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not np.isfinite(args.scale) or args.scale<=0:raise ValueError('Positive finite time scale required')
    with np.load(args.motion,allow_pickle=False) as z:values={k:z[k].copy() for k in z.files}
    times=values['timestamps_s'];assert len(times)>2 and np.all(np.diff(times)>0)
    values['timestamps_s']=times[0]+args.scale*(times-times[0])
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/'motion.npz',**values)
    with np.load(args.output/'motion.npz',allow_pickle=False) as z:
        assert np.array_equal(z['qpos_wxyz'],values['qpos_wxyz'])
    report={'status':'timing_diagnostic_not_training_reference','training_eligible':False,
        'source':str(args.motion),'source_sha256':sha(args.motion),'code_sha256':sha(Path(__file__)),
        'output_sha256':sha(args.output/'motion.npz'),'time_scale':args.scale,'frames':len(times),
        'source_timestamp_span_s':float(times[-1]-times[0]),'output_timestamp_span_s':float(values['timestamps_s'][-1]-values['timestamps_s'][0]),
        'velocity_factor':1/args.scale,'acceleration_factor':1/args.scale**2,
        'limitations':['Identical poses do not certify contact support or dynamics','Source frame indices no longer equal timestamp times source FPS','Reference sampling rate changes; no uniform 50Hz training export is claimed']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
