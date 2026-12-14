"""Test whether one global lift can satisfy geometry and hypothesized supports.

No motion is changed. Inferred support intervals remain hypotheses, not measured
contact truth. Infeasibility is conditional on those intervals and tolerance.
"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,mujoco
from motion_pipeline.plane_geometry import PlaneGeometry


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--anchors',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--support-tolerance-m',type=float,default=.008);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    r=json.loads((a.run/'report.json').read_text(encoding='utf-8'));anchors=json.loads(a.anchors.read_text(encoding='utf-8'));assert anchors['source_sha256']==r['source']['sha256'];assert a.support_tolerance_m>0
    m=mujoco.MjModel.from_xml_path(str(ROOT/r['config']['robot_model']));d=mujoco.MjData(m);plane=PlaneGeometry(m)
    with np.load(a.run/'robot_motion.npz') as z:q=z['qpos_wxyz'];times=z['timestamps_s']
    assert np.allclose(np.diff(times),1/60),'Anchor intervals are defined on the60Hz source grid'
    minimum=np.inf;support=[];groups={}
    for an in anchors['anchors']:groups[(an['body'],an['kind'])]=plane.support_geoms(an['body'],an['kind'])
    for i,pose in enumerate(q):
        d.qpos[:]=pose;mujoco.mj_forward(m,d);minimum=min(minimum,min(plane.lowest(d,g)[0] for g in plane.geoms))
        active={(an['body'],an['kind']) for an in anchors['anchors'] if an['start_output_frame']<=i<=an['end_output_frame']}
        for body,kind in sorted(active):
            height=min(plane.lowest(d,g)[0] for g in groups[(body,kind)])
            support.append({'frame':i,'time_s':float(times[i]),'body':body,'kind':kind,'height_m':height})
    lift=max(0.,-minimum);support_low=max(-x['height_m'] for x in support);support_high=min(a.support_tolerance_m-x['height_m'] for x in support)
    low=max(-minimum,support_low);high=support_high
    by_body={}
    for body in sorted({x['body'] for x in support}):
        h=np.array([x['height_m'] for x in support if x['body']==body]);by_body[body]={'hypothesized_samples':len(h),'before_min_m':float(h.min()),'before_max_m':float(h.max()),'after_global_lift_min_m':float(h.min()+lift),'after_global_lift_max_m':float(h.max()+lift),'after_global_lift_outside_tolerance_samples':int(((h+lift<0)|(h+lift>a.support_tolerance_m)).sum())}
    result={'status':'conditional_contact_height_feasibility_diagnostic_no_motion_change','source_motion_sha256':r['source']['sha256'],'motion_sha256':sha(a.run/'robot_motion.npz'),'run_report_sha256':sha(a.run/'report.json'),'anchor_sha256':sha(a.anchors),'code_sha256':sha(__file__),
        'model':r['config']['robot_model'],'model_sha256':sha(ROOT/r['config']['robot_model']),'minimum_surface_height_m':minimum,'minimal_global_lift_for_surfaces_m':lift,
        'hypothesis':'At listed inferred support frames, corresponding physical foot/palm lowest height is in[0,tolerance]. No stationarity or force assertion.',
        'support_tolerance_m':a.support_tolerance_m,'admissible_constant_shift_interval_m':[low,high],'feasible_under_these_support_hypotheses':bool(low<=high),
        'per_body':by_body,'support_samples':support,'limitations':['Inferred anchors must be independently confirmed before asserting true contact failure.','A sampled geometry result is not a continuous-time or dynamic certificate.','No per-frame lift, contact objective, collision constraint or IK modification was applied.']}
    (a.output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k in ['minimal_global_lift_for_surfaces_m','admissible_constant_shift_interval_m','feasible_under_these_support_hypotheses','per_body']},indent=2))


if __name__=='__main__':main()
