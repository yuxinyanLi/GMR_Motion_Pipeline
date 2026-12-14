"""Read-only linearized feasibility diagnosis for an explicitly failed experiment."""
import argparse,importlib.util,json,shutil,sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motion_pipeline.temporal_ik import derivative_operators


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('experiment',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    settings_json=json.loads((args.experiment/'arguments.json').read_text(encoding='utf-8'));settings_json['output']=str(args.output)
    spec=importlib.util.spec_from_file_location('feasibility_base',ROOT/'scripts/optimize_cmu90_19_temporal.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    def inspect(initial,lower,upper,evaluate,settings,progress=None,checkpoint=None):
        out=args.output;shutil.copyfile(__file__,out/'feasibility_producer.py')
        n,d=initial.shape;size=initial.size;z=initial.ravel();r,J,G,h,meta=evaluate(initial,True)
        D1,D2=derivative_operators(n,d,settings.dt);v=D1@z;a=D2@z
        vb=np.tile(np.broadcast_to(settings.velocity_budget,(d,)),n-1);ab=np.tile(np.broadcast_to(settings.acceleration_budget,(d,)),n-2)
        vb*=max(1.,.85*float(np.max(np.abs(v)/vb)));ab*=max(1.,.85*float(np.max(np.abs(a)/ab)))
        boxlo=np.maximum(lower.ravel()-z,-settings.trust_radius);boxhi=np.minimum(upper.ravel()-z,settings.trust_radius)
        fixed=np.array([],dtype=int) if settings.free_start else np.arange(2*d)
        if not settings.end_stationary and not settings.free_end:fixed=np.r_[fixed,np.arange((n-2)*d,n*d)]
        boxlo[fixed]=0.;boxhi[fixed]=0.
        A=sparse.vstack([D1*settings.dt,-D1*settings.dt,D2*settings.dt**2,-D2*settings.dt**2,G],format='csr')
        b=np.r_[(vb-v)*settings.dt,(vb+v)*settings.dt,(ab-a)*settings.dt**2,(ab+a)*settings.dt**2,h]
        available=np.ones(size,dtype=bool);available[fixed]=False
        immovable=np.flatnonzero((np.asarray(abs(A[:,available]).sum(axis=1)).ravel()<1e-12)&(b< -1e-8))
        boundaries=np.cumsum([len(v),len(v),len(a),len(a),len(h)])
        def describe(i):
            row=A.getrow(int(i));kind=['velocity_upper','velocity_lower','acceleration_upper','acceleration_lower','geometry'][int(np.searchsorted(boundaries,i,side='right'))]
            order=np.argsort(np.abs(row.data))[-8:];cols=row.indices[order]
            return {'row':int(i),'kind':kind,'bound':float(b[i]),'frames':sorted(set((cols//d+settings_json['start']).tolist())),'columns':cols.tolist(),'coefficients':row.data[order].tolist()}
        result={'status':'linearized_feasibility_diagnostic_not_motion_acceptance','experiment':str(args.experiment),'shape':list(A.shape),'immovable_violations':[describe(i) for i in immovable],'meta':meta}
        print('fixed-row violations',json.dumps(result['immovable_violations']),flush=True)
        answer=linprog(np.zeros(size),A_ub=A,b_ub=b,bounds=np.c_[boxlo,boxhi],method='highs')
        result['linear_program']={'status':int(answer.status),'message':answer.message}
        if answer.success:result['linear_program']['max_violation']=float(max((A@answer.x-b).max(),(boxlo-answer.x).max(),(answer.x-boxhi).max()))
        else:
            elastic=linprog(np.r_[np.zeros(size),1.],A_ub=sparse.hstack([A,-np.ones((len(b),1))],format='csr'),b_ub=b,bounds=np.vstack([np.c_[boxlo,boxhi],[0.,np.inf]]),method='highs')
            result['elastic_program']={'status':int(elastic.status),'message':elastic.message}
            if elastic.success:
                result['elastic_program']['minimum_uniform_slack']=float(elastic.x[-1]);duals=np.abs(elastic.ineqlin.marginals);order=np.argsort(duals)[-20:][::-1]
                result['elastic_program']['active_conflicts']=[dict(describe(i),dual=float(duals[i])) for i in order if duals[i]>1e-7]
        (out/'feasibility.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2),flush=True)
        raise SystemExit(0)
    base.solve_hinge_trajectory=inspect
    sys.argv=[__file__]
    for key,value in settings_json.items():
        if value is None or value is False:continue
        sys.argv+=['--'+key.replace('_','-')]
        if value is not True:sys.argv+=[str(value)]
    base.main()


if __name__=='__main__':main()
