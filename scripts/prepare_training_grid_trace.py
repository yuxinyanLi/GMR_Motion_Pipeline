"""Sample local human rotations on the actual training grid, then run SMPL-X FK."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch,mujoco
from motion_pipeline.smplx_adapter import load_human_frames


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--seed',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    r=json.loads((a.parent/'report.json').read_text(encoding='utf-8'));variant=r.get('human_input_variant')
    source=ROOT/variant['corrected_source'] if variant and variant.get('corrected_source') else Path(r['source_path'])
    if variant:
        for name,digest in variant['input_hashes'].items():assert sha(ROOT/name)==digest,name
    with np.load(a.seed,allow_pickle=False) as z:q=z['qpos_wxyz'];times=z['timestamps_s'];idx=z['source_frame_indices'];names=z['joint_names']
    assert np.allclose(np.diff(times),.02) and np.allclose(idx,times*r['time']['source_fps'])
    spec=json.loads((ROOT/'configs/models.local.json').read_text(encoding='utf-8'))['smplx'];torch.set_num_threads(2)
    _,hp,hq,hn,parents,adapter=load_human_frames(source,spec,ROOT,idx)
    model=mujoco.MjModel.from_xml_path(str(ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml'))
    with np.load(a.parent/'trace.npz') as z:
        old_times=z['timestamps_s'];shared=[(i,int(np.argmin(abs(old_times-t)))) for i,t in enumerate(times) if np.min(abs(old_times-t))<1e-8]
        error=float(max(np.abs(hp[i]-z['human_positions_m'][j]).max() for i,j in shared));assert error<5e-6
    dest=a.output/'human_trace_50fps.npz';np.savez_compressed(dest,qpos_wxyz=q,timestamps_s=times,source_frame_indices=idx,human_positions_m=hp,human_quaternions_wxyz=hq,human_joint_names=np.array(hn),human_parents=parents,
        robot_joint_names=names,robot_body_names=np.array([model.body(i).name or 'world' for i in range(model.nbody)]),robot_parents=model.body_parentid.copy())
    result={'status':'true_human_fk_on_training_grid_not_motion_approval','source_motion_id':r['source']['motion_id'],'actual_human_source':str(source.relative_to(ROOT)), 'source_sha256':sha(source),'original_raw_sha256':r['source']['sha256'],'parent_report_sha256':sha(a.parent/'report.json'),'seed_sha256':sha(a.seed),'code_sha256':sha(__file__),
        'body_model_sha256':sha(ROOT/'assets/body_models/smplx/SMPLX_MALE.pkl'),'adapter_sha256':sha(ROOT/'motion_pipeline/smplx_adapter.py'),'frames':len(times),'fps':50,'source_indices_first_last':idx[[0,-1]].tolist(),'shared_time_fk_max_difference_m':error,
        'sampling':'SO3 SLERP of native local root/body rotations; linear root translation; true official SMPL-X FK afterward; no world-joint interpolation','human_adapter':adapter,'output_sha256':sha(dest),'training_eligible':False}
    (a.output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:result[k] for k in ['frames','fps','shared_time_fk_max_difference_m']}))


if __name__=='__main__':main()
