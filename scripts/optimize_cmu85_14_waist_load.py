"""85_14-only: joint/root jerk regularization and necessary waist-effort targets."""
import argparse,csv,hashlib,importlib.util,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
import osqp
from scipy import sparse
from motion_pipeline.required_joint_effort import RequiredJointEffort
from motion_pipeline.force_fit_derivatives import FastForceFitResidual
from scripts.optimize_training_force_fit_fast import power_residual

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--waist-seed-screen',type=Path,required=True)
    p.add_argument('--waist-weight',type=float,default=120.)
    p.add_argument('--waist-target-fraction',type=float,default=.9)
    p.add_argument('--jerk-weight',type=float,default=.001)
    p.add_argument('--waist-velocity',type=float,default=4.)
    p.add_argument('--waist-acceleration',type=float,default=60.)
    p.add_argument('--root-reference-cost',type=float,default=10.)
    p.add_argument('--qp-scale',type=float,default=.001)
    p.add_argument('--full-force-weight',type=float,default=0.)
    p.add_argument('--force-peak-guard',action='store_true')
    p.add_argument('--jerk-growth-guard',action='store_true')
    p.add_argument('--fixed-positive-margin-rows',action='store_true')
    opts,rest=p.parse_known_args();sys.argv=[sys.argv[0]]+rest
    spec=importlib.util.spec_from_file_location('waist_temporal_base',ROOT/'scripts/optimize_cmu90_19_temporal.py')
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base);original=base.solve_hinge_trajectory;record={}
    def solve(initial,lower,upper,evaluate,settings,progress=None,checkpoint=None):
        closure=dict(zip(evaluate.__code__.co_freevars,[c.cell_contents for c in evaluate.__closure__]))
        args=closure['args'];coordinates=closure['coordinates'];indices=closure['indices'];selected=coordinates.joints.tolist()
        with np.load(args.sampled_trace,allow_pickle=False) as z:names=z['robot_joint_names'].tolist()
        parent_report=json.loads((args.parent/'report.json').read_text(encoding='utf-8'))
        if parent_report['source']['motion_id']!='cmu:85_14' or coordinates.policy not in ('free','fixed'):raise ValueError('85_14 free or fixed root only')
        if len(indices)!=len(initial):raise ValueError('Unexpected coordinates')
        out=args.output
        shutil.copyfile(__file__,out/'waist_load_wrapper.py');shutil.copyfile(ROOT/'motion_pipeline/required_joint_effort.py',out/'required_joint_effort.py')
        (out/'waist_arguments.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(opts).items()},indent=2),encoding='utf-8')
        seed_screen=json.loads((opts.waist_seed_screen/'report.json').read_text(encoding='utf-8'))
        if seed_screen['motion_sha256']!=sha(args.seed):raise ValueError('Screen must match exact seed')
        with (opts.waist_seed_screen/'frames.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        foot_frames={int(r['frame']) for r in rows if r['candidate_contact_bodies'] and all('ankle_roll_link' in b for b in r['candidate_contact_bodies'].split(';'))}
        frames=[local for local,i in enumerate(indices) if int(i) in foot_frames]
        m=mujoco.MjModel.from_xml_path(str(args.robot_model))
        joints=['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
        fitter=RequiredJointEffort(m,coordinates,settings.dt,frames,joints,opts.waist_weight,opts.waist_target_fraction)
        force=None
        if opts.full_force_weight:
            force=FastForceFitResidual(mujoco.MjModel.from_xml_path(str(args.robot_model)),coordinates,settings.dt,list(range(len(initial))),opts.full_force_weight,.015)
            for name in ['force_fit_residual.py','force_fit_derivatives.py']:shutil.copyfile(ROOT/'motion_pipeline'/name,out/name)
        if opts.fixed_positive_margin_rows:
            if coordinates.policy!='fixed':raise ValueError('Fixed geometry margin exception needs fixed root')
            for name in ['audit/report.json','interpolation.json']:
                baseline=json.loads((args.seed.parent/name).read_text(encoding='utf-8'))
                assert baseline['motion_sha256']==sha(args.seed)
                assert baseline['all_mesh_min_height_m']>=0
                self_key='minimum_physical_and_hand_proxy_distance_m' if name.startswith('audit') else 'self_proxy_min_signed_distance_m'
                assert baseline[self_key]>=0
        settings.qp_objective_scale=opts.qp_scale
        settings.reference_cost=tuple([opts.root_reference_cost]*coordinates.prefix+[.01]*len(selected))
        vb=np.broadcast_to(settings.velocity_budget,(initial.shape[1],)).copy();ab=np.broadcast_to(settings.acceleration_budget,(initial.shape[1],)).copy()
        for joint in joints:
            c=coordinates.prefix+selected.index(names.index(joint));vb[c]=opts.waist_velocity;ab[c]=opts.waist_acceleration
        settings.velocity_budget=tuple(vb);settings.acceleration_budget=tuple(ab)
        n,dim=initial.shape
        D=sparse.diags([-np.ones(n-3),3*np.ones(n-3),-3*np.ones(n-3),np.ones(n-3)],[0,1,2,3],shape=(n-3,n),format='csc')
        Jjerk=opts.jerk_weight*sparse.kron(D,sparse.eye(dim),format='csc')/settings.dt**3
        waist_columns=[coordinates.prefix+selected.index(names.index(j)) for j in joints]
        initial_jerk=np.sqrt(np.mean(np.diff(initial[:,waist_columns],n=3,axis=0)**2,axis=0))
        peak_limit=None
        if force:
            _,_,fm=force.evaluate(initial,False);peak_limit=fm['maximum_residual_component']
            record['initial_full_force_component_peak']=peak_limit
        def extended(x,jacobian):
            r,J,G,h,meta=evaluate(x,jacobian);wr,wj,wm=fitter.evaluate(x,jacobian)
            meta['waist_necessary_effort']=wm
            residuals=[r,wr,Jjerk@x.ravel()];jacobians=[J,wj,Jjerk] if jacobian else []
            if force:
                fr,fj,fm=force.evaluate(x,jacobian);fr,fj=power_residual(fr,fj if jacobian else None,opts.full_force_weight,2.)
                residuals.append(fr)
                if jacobian:jacobians.append(fj)
                meta['full_bounded_force_fit']=fm
                if opts.force_peak_guard:meta['quality_guard_ok']=fm['maximum_residual_component']<=peak_limit+1e-4
            if opts.jerk_growth_guard:
                rms=np.sqrt(np.mean(np.diff(x[:,waist_columns],n=3,axis=0)**2,axis=0))
                meta['quality_guard_ok']=meta.get('quality_guard_ok',True) and bool(np.all(rms<=initial_jerk*1.01+1e-10))
            if jacobian and opts.fixed_positive_margin_rows and meta['min_variable_mesh_clearance_m']>=0 and meta['minimum_self_distance_m']>=0:
                empty=np.asarray(abs(G).sum(axis=1)).ravel()<1e-12
                drop=empty&(h<0)&(h>=-.001)
                meta['fixed_positive_margin_rows_omitted']=int(drop.sum())
                G=G[~drop];h=h[~drop]
            return np.concatenate(residuals),sparse.vstack(jacobians,format='csc') if jacobian else None,G,h,meta
        wr,wj,_=fitter.evaluate(initial,True)
        active=int(np.argmax(abs(wr)))//3;local=frames[active];c=local*dim+2;eps=2e-6
        xp=initial.copy();xm=initial.copy();xp.ravel()[c]+=eps;xm.ravel()[c]-=eps
        numerical=(fitter.evaluate(xp,False)[0]-fitter.evaluate(xm,False)[0])/(2*eps)
        err=float(abs(numerical-wj[:,c].toarray().ravel()).max());scale=max(1.,float(abs(numerical).max()))
        if err>.02 and err/scale>.005:raise AssertionError(('Necessary effort derivative',err,err/scale))
        record.update(frames=frames,global_frames=[int(indices[i]) for i in frames],joint_names=joints,nominal_effort_limits_nm=fitter.limits.tolist(),derivative_check_max_abs=err,derivative_check_relative=err/scale,seed_screen_sha256=sha(opts.waist_seed_screen/'report.json'),jerk_coordinate_note='Third differences of actual XYZ/hinges and local root rotation offsets; not a hardware jerk bound',**{k:str(v) if isinstance(v,Path) else v for k,v in vars(opts).items()})
        # Preserve the first exact QP so a solver failure can be distinguished
        # from genuinely incompatible constraints without repeating FK.
        from unittest.mock import patch
        original_qp=osqp.OSQP
        class RecordingQP(original_qp):
            def setup(self,**kwargs):
                if len(kwargs['q'])==initial.size and not (out/'first_qp.npz').exists():
                    arrays={k:kwargs[k] for k in ['q','l','u']}
                    for key in ['A','P']:
                        mat=kwargs[key].tocsc();arrays.update({key+'_data':mat.data,key+'_indices':mat.indices,key+'_indptr':mat.indptr,key+'_shape':np.array(mat.shape)})
                    np.savez_compressed(out/'first_qp.npz',**arrays)
                return super().setup(**kwargs)
        with patch('motion_pipeline.temporal_ik.osqp.OSQP',RecordingQP):
            return original(initial,lower,upper,extended,settings,progress,checkpoint)
    base.solve_hinge_trajectory=solve;base.main()
    out=Path(rest[rest.index('--output')+1]);report=json.loads((out/'report.json').read_text(encoding='utf-8'))
    report['method']='Independent complete-motion adaptation: selected-coordinate jerk and necessary waist effort, optional full-body force residual and non-regression guards'
    report['waist_load_extension']=dict(record,wrapper_sha256=sha(out/'waist_load_wrapper.py'),module_sha256=sha(out/'required_joint_effort.py'),limitations=['Necessary waist effort only on frozen seed foot-only frames; final contacts and full-body force fit must be rechecked','Soft target, not a dynamic feasibility certificate','No time scaling, filtering output, policy or training'])
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

if __name__=='__main__':main()
