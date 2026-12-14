"""Audit inferred static material points; this is not contact-force measurement."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from motion_pipeline.contact_targets import infer_static_anchors
from motion_pipeline.mesh_separation import MeshSeparation


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def audit(model,q,anchors,times=None,anchor_fps=60.):
    if times is None:times=np.arange(len(q))/60
    data=mujoco.MjData(model);paths=[[] for _ in anchors];phase_times=[[] for _ in anchors]
    separation=MeshSeparation(model);minimum=np.inf;negative_frames=[];closest=None
    for i,pose in enumerate(q):
        data.qpos[:]=pose;mujoco.mj_forward(model,data)
        _,_,dist,_,pair=separation.query(data,np.arange(model.nv),False)
        if dist<minimum:minimum=dist;closest={'output_frame':i,'geom_pair':pair}
        if dist<-.00001:negative_frames.append(i)
        for k,a in enumerate(anchors):
            if a.get('start_time_s',a['start_output_frame']/anchor_fps)-1e-8<=times[i]<=a.get('end_time_s',a['end_output_frame']/anchor_fps)+1e-8:
                b=model.body(a['body']).id
                point=data.xpos[b]+data.xmat[b].reshape(3,3)@a['body_local_point']
                paths[k].append(point)
                phase_times[k].append(times[i])
    rows=[]
    for k,(a,path) in enumerate(zip(anchors,paths)):
        path=np.array(path);target=np.array(a['world_target']);delta=path-target
        rows.append({'anchor':k,'body':a['body'],'source_marker':a['source_marker'],
            'start':a['start_output_frame'],'end':a['end_output_frame'],'frames':len(path),
            'target_error_mean_m':float(np.linalg.norm(delta,axis=1).mean()),
            'target_error_max_m':float(np.linalg.norm(delta,axis=1).max()),
            'xy_slip_range_m':float(np.linalg.norm(path[:,:2]-np.median(path[:,:2],axis=0),axis=1).max()),
            'xy_speed_max_m_s':float((np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)/np.diff(phase_times[k])).max()) if len(path)>1 else 0.,
            'point_height_min_m':float(path[:,2].min()),'point_height_max_m':float(path[:,2].max())})
    return rows,{'minimum_signed_proxy_distance_m':minimum,'negative_proxy_distance_frames':negative_frames,'closest':closest,
        'geometry_policy':'Original enabled physical geoms plus rubber hand meshes, same-weld/direct-parent pairs excluded'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--parent',type=Path,help='Owning source run; required for source-specific contact inference on another motion');p.add_argument('--robot-model',type=Path);p.add_argument('--anchors',type=Path);p.add_argument('--surface-band',type=float,default=.001);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_xml_path(str(args.robot_model or ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'))
    with np.load(args.motion,allow_pickle=False) as z:q=z['qpos_wxyz'];indices=z['source_frame_indices'];times=z['timestamps_s']
    if args.anchors:
        anchor_document=json.loads(args.anchors.read_text(encoding='utf-8'));all_anchors=anchor_document['anchors'];anchors=[a for a in all_anchors if not a.get('height_only',False)];anchor_fps=float(anchor_document.get('fps',60))
    else:
        if not np.allclose(indices,np.round(indices)):raise ValueError('Use frozen source-phase anchors for a fractionally resampled motion')
        indices=np.round(indices).astype(int)
        parent=args.parent or ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2'
        report=json.loads((parent/'report.json').read_text(encoding='utf-8'));source=Path(report['source_path'])
        assert sha(source)==report['source']['sha256']
        with np.load(source,allow_pickle=False) as z:
            anchors=infer_static_anchors(model,z['markers'][indices],z['labels'].tolist(),q,.9*report['human_adapter']['height_proxy_m']/1.8,dt=float(np.median(np.diff(times))),surface_band=args.surface_band)
        all_anchors=anchors;anchor_fps=1/float(np.median(np.diff(times)))
        (args.output/'anchors.json').write_text(json.dumps({'status':'kinematically_inferred_not_force_validated','source_sha256':sha(source),'seed_sha256':sha(args.motion),'code_sha256':sha(ROOT/'motion_pipeline/contact_targets.py'),'parameters':{'height_m':.08,'xy_speed_m_s':.25,'minimum_frames':5,'max_xy_radius_m':.03,'robot_low_surface_band_m':args.surface_band,'position_cost':80.,'world_scale':.9*report['human_adapter']['height_proxy_m']/1.8},'anchors':anchors},indent=2),encoding='utf-8')
    rows,collision=audit(model,q,anchors,times,anchor_fps)
    with (args.output/'contacts.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['anchor','body','source_marker','start','end','frames']);w.writeheader();w.writerows(rows)
    summary={kind:{'phases':len([a for a in anchors if a['kind']==kind]),'mean_anchor_error_m':float(np.mean([r['target_error_mean_m'] for r,a in zip(rows,anchors) if a['kind']==kind])),
        'max_phase_xy_slip_m':max((r['xy_slip_range_m'] for r,a in zip(rows,anchors) if a['kind']==kind),default=None),
        'max_point_height_m':max((r['point_height_max_m'] for r,a in zip(rows,anchors) if a['kind']==kind),default=None)} for kind in ['hand','foot']}
    result={'status':'static_contact_diagnostic_not_training_approval','motion':str(args.motion),'motion_sha256':sha(args.motion),'code_sha256':sha(__file__),'phases':rows,'summary':summary,'self_collision':collision,'anchor_fps':anchor_fps,'height_only_phases_excluded_from_static_XY_test':sum(a.get('height_only',False) for a in all_anchors),
        'limitations':['Contact candidates inferred from source height and XY speed, not measured forces','Single material point per phase does not constrain full sole/palm orientation','Convex proxies and sampled frames only; no dynamics validation']}
    (args.output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({'summary':summary,'self_collision':collision},indent=2))


if __name__=='__main__':main()
