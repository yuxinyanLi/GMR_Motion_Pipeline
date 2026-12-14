"""Phase-local XY correction of root/local scale mismatch; no orientation edits."""
import numpy as np


def smoothstep(x):
    x=np.clip(x,0.,1.)
    return x**3*(10+x*(-15+6*x))


def phase_correction(times, root_positions, phases, scale_difference, ramp_s=.08):
    times=np.asarray(times);root_positions=np.asarray(root_positions)
    result=np.zeros_like(root_positions,dtype=float)
    for start,end in phases:
        if end<=start:raise ValueError('Positive phase duration required')
        start_root=np.array([np.interp(start,times,root_positions[:,j]) for j in range(3)])
        clipped=np.clip(times,start,end)
        path=np.stack([np.interp(clipped,times,root_positions[:,j]) for j in range(3)],axis=1)
        ramp=min(ramp_s,(end-start)/3)
        weight=smoothstep((times-start)/ramp)*(1-smoothstep((times-end)/ramp_s))
        result[:,:2]-=weight[:,None]*scale_difference*(path-start_root)[:,:2]
    return result


def load_corrections(path,times):
    import json
    with open(path,encoding='utf-8') as f:r=json.load(f)
    if not np.array_equal(np.array(r['timestamps_s']),times):raise ValueError('Correction time grid mismatch')
    result={body:np.asarray(v,dtype=float) for body,v in r['corrections_m'].items()}
    if not all(v.shape==(len(times),3) and np.isfinite(v).all() and np.all(v[:,2]==0) for v in result.values()):raise ValueError('Invalid XY correction')
    return result
