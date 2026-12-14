"""Merge disjoint repairs of one complete seed; require unchanged fixed seams."""
import argparse,copy,hashlib,json,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=Path,required=True);p.add_argument('--experiments',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.relative_to(ROOT)
    if out.exists():raise FileExistsError(out)
    with np.load(args.seed,allow_pickle=False) as z:seed={k:z[k].copy() for k in z.files}
    q=seed['qpos_wxyz'].copy();used=np.zeros(len(q),dtype=bool);records=[];reports=[]
    for exp in args.experiments:
        report=json.loads((exp/'report.json').read_text(encoding='utf-8'));reports.append(report)
        assert report['seed_sha256']==sha(args.seed) and report['output_sha256']==sha(exp/'motion.npz')
        if not any(h.get('accepted') for h in report['iterations']):raise ValueError(f'No accepted update in {exp}')
        with np.load(exp/'motion.npz',allow_pickle=False) as z:
            candidate=z['qpos_wxyz'];assert np.array_equal(z['timestamps_s'],seed['timestamps_s']) and np.array_equal(z['source_frame_indices'],seed['source_frame_indices']) and np.array_equal(z['joint_names'],seed['joint_names'])
        start,end=report['window_output_frames'];assert not report['settings']['free_start'] and not report['settings']['free_end']
        assert np.array_equal(candidate[start:start+2],seed['qpos_wxyz'][start:start+2]) and np.array_equal(candidate[end-1:end+1],seed['qpos_wxyz'][end-1:end+1])
        changed=np.any(candidate!=seed['qpos_wxyz'],axis=1);allowed=np.zeros(len(q),dtype=bool);allowed[start+2:end-1]=True
        assert not np.any(changed & ~allowed) and not np.any(changed & used)
        q[changed]=candidate[changed];used|=changed
        records.append({'experiment':str(exp),'report_sha256':sha(exp/'report.json'),'motion_sha256':sha(exp/'motion.npz'),'window':[start,end],'changed_frames':np.where(changed)[0].tolist(),'settings':report['settings'],'iterations':report['iterations'],'force_fit_extension':report.get('force_fit_extension')})
    first=reports[0]
    for report in reports[1:]:
        for key in ['parent_run','parent_report_sha256','parent_trace_sha256','human_trace_sha256','robot_model','optimizer_sha256','runtime_module_hashes']:
            assert report[key]==first[key],key
    out.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,out/'producer.py')
    exp=args.experiments[0]
    for file in exp.glob('*.py'):
        if file.name=='producer.py':continue
        for other in args.experiments[1:]:assert sha(file)==sha(other/file.name),file.name
        shutil.copyfile(file,out/file.name)
    np.savez_compressed(out/'motion.npz',qpos_wxyz=q,timestamps_s=seed['timestamps_s'],source_frame_indices=seed['source_frame_indices'],joint_names=seed['joint_names'])
    report=copy.deepcopy(first)
    report.update(status='complete_disjoint_window_union_pending_independent_audit',method='Exact union of independently optimized disjoint windows from one complete seed; fixed shared seam poses preserved byte-for-byte',question='Can separate force-aware window repairs improve the complete clip without removing or overlapping frames?',code_sha256=sha(out/'producer.py'),output_sha256=sha(out/'motion.npz'),settings={'window_settings':[r['settings'] for r in records]},window_output_frames=None,iterations=[],window_records=records,force_fit_extension={'windows':[r['force_fit_extension'] for r in records],'scope':'Window-local objectives; independent whole-clip acceptance required'},termination={'status':'completed_disjoint_union_not_global_solver_convergence'},subframe_geometry={'subdivisions':4,'window_constraints':[r.get('subframe_geometry') for r in reports],'whole_clip_audit_required':True})
    dt=float(np.median(np.diff(seed['timestamps_s'])));step=np.abs(np.diff(q[:,7:],axis=0));i,j=np.unravel_index(step.argmax(),step.shape)
    report['candidate']={'max_joint_step_deg':float(np.degrees(step.max())),'peak_joint':str(seed['joint_names'][j]),'peak_source_pair':seed['source_frame_indices'][i:i+2].tolist(),'max_joint_speed_rad_s':float((step/dt).max()),'max_joint_acceleration_rad_s2':float(np.abs(np.diff(q[:,7:],n=2,axis=0)/dt**2).max())}
    inputs=[args.seed]+[file for exp in args.experiments for file in [exp/'motion.npz',exp/'report.json']]
    report['input_hashes'].update({str(path.resolve().relative_to(ROOT)):sha(path) for path in inputs})
    report['training_eligible']=False;report['limitations'].append('The merge is exact, but contact-force feasibility at seams must be checked on the complete merged trajectory')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps({'output':str(out),'frames':len(q),'changed_frames':int(used.sum()),'candidate':report['candidate']},indent=2))


if __name__=='__main__':main()
