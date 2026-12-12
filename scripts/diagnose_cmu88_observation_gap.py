"""Confirm source-cache residuals and isolate 88_05's suspect observation window.

This is an input quality gate, not synthetic ground truth or an automatic fix.
No observations, pose parameters or robot results are modified.
"""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from audit_cmu88_input import sha,save
from motion_pipeline.source_marker_cache import cache_entry,literal_pickle,Record


def main():
    out=ROOT/'evaluation/diagnostics/cmu88_observation_gap_v1';out.mkdir(exist_ok=False)
    source=ROOT/'projects/01_run_up_backflip/derived/cmu_88_05/timing_60fps_v1/88_05_stageii.npz'
    surface=ROOT/'evaluation/diagnostics/cmu88_marker_surface_v1/report.json'
    with np.load(source,allow_pickle=False) as z:m=z['markers'];names=z['labels'].tolist()
    labels=cache_entry(source,'labels_obs.npy');sim=cache_entry(source,'markers_sim.npy');obs=cache_entry(source,'markers_obs.npy')
    error=np.full((149,len(names)),np.nan)
    for i,ns in enumerate(labels):
        cols=[names.index(n) for n in ns]
        assert np.array_equal(obs[i],m[i,cols])
        error[i,cols]=np.linalg.norm(sim[i]-obs[i],axis=1)
    # A GLOBAL/REDUCE sequence remains an inert value, never a call.
    harmless_symbolic=literal_pickle(b'\x80\x03cos\nsystem\nX\x04\x00\x00\x00NOOP\x85R.')
    assert isinstance(harmless_symbolic,Record) and harmless_symbolic.arguments==('NOOP',)
    pairs=[('LELB','LOWR'),('LFRM','LOWR'),('LFIN','LOWR'),('LFRM','LELB'),('LUPA','LELB')]
    controls=np.r_[40:51,61:72]
    distances={a+'_'+b:np.linalg.norm(m[:,names.index(a)]-m[:,names.index(b)],axis=1) for a,b in pairs}
    ranges={k:{'nearby_control_source_indices':controls.tolist(),'control_median_m':float(np.median(v[controls])),
        'control_min_m':float(v[controls].min()),'control_max_m':float(v[controls].max()),
        'suspect_51_60_min_m':float(v[51:61].min()),'suspect_51_60_max_m':float(v[51:61].max())} for k,v in distances.items()}
    selected=['LELB','LFRM','LIWR','LOWR','LFIN'];cols=[names.index(n) for n in selected]
    rows=[]
    for i in range(149):
        row={'source_frame':i,'c3d_absolute_frame':i+122,'timestamp_s':i/60,
            'status':'suspect_observation_and_fit' if 51<=i<=60 else ('boundary_review' if i in (50,61) else 'not_approved_by_this_check')}
        row.update({k+'_distance_m':float(v[i]) for k,v in distances.items()})
        row.update({n+'_original_fit_error_m':float(error[i,names.index(n)]) for n in selected})
        rows.append(row)
    with (out/'source_review.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    s=json.loads(surface.read_text(encoding='utf-8'))
    geometry=s['variants']['source_mean']
    old_model=json.loads((ROOT/'evaluation/diagnostics/cmu88_input_refit_v2/report.json').read_text(encoding='utf-8'))
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'code_sha256':sha(__file__),
        'question':'Does the suspect residual come solely from our approximate measurement model, and is the existing refit supported by original fitting evidence?',
        'input_hashes':{str(p.relative_to(ROOT)):sha(p) for p in (source,surface,ROOT/'motion_pipeline/source_marker_cache.py')},
        'sampling':{'fps':60,'frames':149,'coordinates':'metres, source axes, unmodified','source_indices_zero_based':True},
        'source_cache_observations_exactly_match_npz':True,'cache_globals_executed':False,
        'distance_evidence':ranges,'suspect_source_window':[51,60],'boundary_source_indices':[50,61],
        'suspect_c3d_absolute_window':[173,182],
        'original_cache_window_32_69_five_marker_mean_error_m':float(np.nanmean(error[32:70,cols])),
        'original_cache_window_32_69_five_marker_max_error_m':float(np.nanmax(error[32:70,cols])),
        'original_cache_frame53_LOWR_error_m':float(error[53,names.index('LOWR')]),
        'previous_candidate_review':{'candidate':'projects/01_run_up_backflip/derived/cmu_88_05/input_left_arm_UNACCEPTED_v1',
            'decision':'REJECTED_FOR_INPUT_PROMOTION','reason':'Mean improvement is not robust to a measurement model that is closer to original stored fit predictions; worst-point residual also worsens',
            'old_approximation_source_mean_m':old_model['baseline']['marker_mean_error_m'],
            'old_approximation_candidate_mean_m':old_model['trials']['10p0']['marker_mean_error_m'],
            'closer_surface_model_source_mean_m':geometry['window_metrics']['source_surface']['mean_m'],
            'closer_surface_model_candidate_mean_m':geometry['window_metrics']['candidate_surface']['mean_m'],
            'closer_surface_model_source_max_m':geometry['window_metrics']['source_surface']['max_m'],
            'closer_surface_model_candidate_max_m':geometry['window_metrics']['candidate_surface']['max_m']},
        'confirmed':'Original stored fitting predictions already have large local residuals. Public marker distances change sharply in the same interval. The previous refit does not solve the input-fidelity problem.',
        'not_confirmed':['Specific cause such as occlusion, marker relabeling or interpolation',
            'True human wrist orientation during the suspect interval',
            'Perfect reconstruction of the exact MoSh attachment/model'],
        'decision':'INPUT_GATE_NOT_PASSED: preserve timing-corrected source, reject old local candidate for promotion, annotate suspect interval; no new G1 IK or training',
        'next_recovery_requirement':'An explicit observation-reconstruction/uncertainty policy with independent validation is required before accepting full-clip reference input. Mere rotation interpolation cannot establish truth.',
        'limitations':['Distance anomalies are statistical/geometric evidence, not proof that every named marker is wrong',
            'Frames outside the suspect window are not automatically approved',
            'Stored source-fit predictions are not independent capture ground truth',
            'No trajectory or existing output changed']}
    save(out/'report.json',result)
    save(ROOT/'evaluation/reports/cmu88_observation_gap_v1.json',result)
    print(json.dumps({'distance_evidence':ranges,'candidate_review':result['previous_candidate_review']},indent=2))


if __name__=='__main__':main()
