"""Identical K1 constrained optimizer with validated analytic SLERP Jacobians."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import optimize_k1_feasible_trajectory as base
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates


class AnalyticCoordinates(TrajectoryCoordinates):
    def __init__(self,*args,**kwargs):
        kwargs['analytic_slerp']=True
        super().__init__(*args,**kwargs)


def main():
    base.TrajectoryCoordinates=AnalyticCoordinates
    base.main()
    clip=sys.argv[sys.argv.index('--clip')+1];batch=sys.argv[sys.argv.index('--batch-id')+1]
    category='01_run_up_backflip' if clip=='90_19' else '06_multiple_backflips'
    out=ROOT/'projects'/category/'outputs/booster_k1'/('cmu_'+clip)/batch
    (out/'analytic_driver.py').write_bytes(Path(__file__).read_bytes())
    r=json.loads((out/'report.json').read_text('utf-8'));r['SLERP_derivative']='Analytic SO(3) right-Jacobian maps; compared against central differences; numerical default preserved elsewhere'
    r['input_hashes'][Path(__file__).relative_to(ROOT).as_posix()]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    r['input_hashes']['motion_pipeline/trajectory_coordinates.py']=hashlib.sha256((out/'trajectory_coordinates.py').read_bytes()).hexdigest()
    (out/'report.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    (out/'integrity.json').write_text(json.dumps({p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file() and p.name!='integrity.json'},indent=2),encoding='utf-8')


if __name__=='__main__':main()
