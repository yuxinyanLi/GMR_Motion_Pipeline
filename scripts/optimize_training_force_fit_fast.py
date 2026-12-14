"""Explicit extension of temporal IK with nominal bounded force-fit objectives."""
import argparse,hashlib,importlib.util,json,shutil,sys
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco
from motion_pipeline.force_fit_derivatives import FastForceFitResidual as ForceFitResidual


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def power_residual(residual,jacobian,weight,power):
    """Positive norm power: power2 gives a fourth-power least-squares cost."""
    norm=residual/weight
    result=weight*norm**power
    derivative=sparse.diags(power*norm**(power-1),format='csc')@jacobian if jacobian is not None else None
    return result,derivative


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--force-start',type=int);p.add_argument('--force-end',type=int);p.add_argument('--force-frames',type=Path);p.add_argument('--force-weight',type=float,default=20.);p.add_argument('--force-margin',type=float,default=.015);p.add_argument('--qp-objective-scale',type=float,default=.001)
    p.add_argument('--force-power',type=float,choices=[1.,2.],default=1.)
    args,rest=p.parse_known_args();sys.argv=[sys.argv[0]]+rest
    source=ROOT/'scripts/optimize_cmu90_19_temporal.py'
    spec=importlib.util.spec_from_file_location('temporal_force_base',source);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    original=base.solve_hinge_trajectory;metadata={}
    def solve(initial,lower,upper,evaluate,settings,progress=None,checkpoint=None):
        if not 0<args.qp_objective_scale<=1:raise ValueError('Positive objective scale required')
        settings.qp_objective_scale=args.qp_objective_scale
        closure=dict(zip(evaluate.__code__.co_freevars,[c.cell_contents for c in evaluate.__closure__]))
        coordinates=closure['coordinates'];xml=closure['args'].robot_model or ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml';model=mujoco.MjModel.from_xml_path(str(xml))
        output=closure['args'].output
        shutil.copyfile(ROOT/'motion_pipeline/force_fit_derivatives.py',output/'force_fit_derivatives.py')
        shutil.copyfile(__file__,output/'force_fit_wrapper.py');shutil.copyfile(ROOT/'motion_pipeline/force_fit_residual.py',output/'force_fit_residual.py')
        (output/'force_fit_arguments.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2),encoding='utf-8')
        if args.force_frames:
            selection=json.loads(args.force_frames.read_text(encoding='utf-8'))
            if selection['motion_sha256']!=sha(closure['args'].seed):raise ValueError('Force selection must match exact seed')
            frames=selection['frames'];shutil.copyfile(args.force_frames,output/'force_frame_selection.json')
        else:
            if args.force_start is None or args.force_end is None:raise ValueError('Specify force interval or frame selection')
            frames=list(range(args.force_start,args.force_end+1))
        if not frames or not all(0<=i<len(initial) for i in frames):raise ValueError('Invalid force-fit frames')
        fitter=ForceFitResidual(model,coordinates,settings.dt,frames,args.force_weight,args.force_margin)
        def force_eval(x,jacobian):
            fr,fj,fm=fitter.evaluate(x,jacobian)
            fr,fj=power_residual(fr,fj if jacobian else None,args.force_weight,args.force_power)
            return fr,fj,fm
        def extended(x,jacobian):
            r,J,G,h,meta=evaluate(x,jacobian);fr,fj,fm=force_eval(x,jacobian)
            meta['bounded_force_fit']=fm
            return np.r_[r,fr],sparse.vstack([J,fj],format='csc') if jacobian else None,G,h,meta
        # One directional envelope derivative at a fixed contact set; this checks
        # the actual projection objective rather than only raw inverse dynamics.
        fr,J,_=force_eval(initial,True);local=frames[len(frames)//2];c=local*initial.shape[1]+2;eps=2e-6
        xp=initial.copy();xm=initial.copy();xp.ravel()[c]+=eps;xm.ravel()[c]-=eps
        numerical=(force_eval(xp,False)[0]-force_eval(xm,False)[0])/(2*eps)
        err=float(np.max(np.abs(numerical-J[:,c].toarray().ravel())))
        # Active contact/projection branches are nonsmooth; a failed gate is
        # retained as a diagnostic, never silently used for optimization.
        scale=max(1.,float(np.max(np.abs(numerical))),float(np.max(np.abs(J[:,c].toarray()))))
        if err>.02 and err/scale>.005:raise AssertionError(('Force-fit envelope derivative',err,err/scale))
        metadata.update(envelope_check_max_abs_error=err,envelope_check_relative_to_column=err/scale,envelope_tolerance_policy="Absolute 0.02 or relative 0.5 percent for frozen-material-contact approximation",frames=fitter.frames,weight=args.force_weight,query_margin_m=args.force_margin,residual_power=args.force_power,cost_note='Power2 gives fourth-power cost, emphasizing large residuals; not an exact minimax guarantee')
        answer=original(initial,lower,upper,extended,settings,progress,checkpoint)
        metadata["projection_solver_counts"]=fitter.diagnostics.copy()
        return answer
    base.solve_hinge_trajectory=solve
    # Preserve both the wrapper and exact underlying numerical producer.
    base.main()
    out=Path(rest[rest.index('--output')+1])
    report=json.loads((out/'report.json').read_text(encoding='utf-8'));report['force_fit_extension']=dict(metadata,wrapper_sha256=sha(out/'force_fit_wrapper.py'),module_sha256=sha(out/'force_fit_residual.py'),policy='Bounded motor torques and nearby nonnegative friction-pyramid floor forces; envelope objective, no forward simulation')
    report['force_fit_extension']['derivative_module_sha256']=sha(out/'force_fit_derivatives.py')
    report['method']='Training adaptation extension: multi-frame Gauss-Newton/OSQP with bounded inverse-dynamics force-fit envelope objective, geometry and recorded contact constraints'
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()
