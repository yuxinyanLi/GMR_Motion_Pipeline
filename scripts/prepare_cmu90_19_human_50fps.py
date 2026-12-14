"""Original 120Hz local rotations -> 50Hz local SO(3) samples -> genuine SMPL-X FK."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np,torch
from motion_pipeline.smplx_adapter import load_human_frames


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    out=ROOT/'evaluation/diagnostics/cmu90_19_human_50fps_v1';out.mkdir(parents=True,exist_ok=False)
    parent=ROOT/'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261212_pair_ground_v2'
    original=ROOT/'projects/01_run_up_backflip/motions/90_19_stageii.npz';seed=ROOT/'evaluation/diagnostics/cmu90_19_training_model_repair_v2/supermimic_reference/reference_qpos_50fps.npz'
    with np.load(seed,allow_pickle=False) as z:q=z['qpos_wxyz'].astype(float);times=z['timestamps_s'];source_indices=z['source_frame_indices'];names=z['joint_names']
    spec=json.loads((ROOT/'configs/models.local.json').read_text(encoding='utf-8'))['smplx'];torch.set_num_threads(2)
    frames,positions,quaternions,human_names,parents,adapter=load_human_frames(original,spec,ROOT,source_indices)
    model=mujoco.MjModel.from_xml_path(str(ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml'))
    with np.load(parent/'trace.npz',allow_pickle=False) as z:
        shared=np.arange(0,len(times),5);old=shared//5*6
        error=float(np.abs(positions[shared]-z['human_positions_m'][old]).max());assert error<5e-6,error
    np.savez_compressed(out/'human_trace_50fps.npz',qpos_wxyz=q,timestamps_s=times,source_frame_indices=source_indices,
        human_positions_m=positions,human_quaternions_wxyz=quaternions,human_joint_names=np.array(human_names),human_parents=parents,
        robot_joint_names=names,robot_body_names=np.array([model.body(i).name or 'world' for i in range(model.nbody)]),robot_parents=model.body_parentid.copy())
    report={'status':'true_smplx_fk_on_training_time_grid','source_sha256':sha(original),'code_sha256':sha(__file__),'adapter_sha256':sha(ROOT/'motion_pipeline/smplx_adapter.py'),'seed_sha256':sha(seed),'frames':len(times),'fps':50.,'timestamps_first_last':times[[0,-1]].tolist(),
        'sampling':'Local root/body rotations SLERP at fractional original 120Hz frame positions; root translation linear; then SMPL-X FK; original betas and zero-hand/face policy retained',
        'common_60_50_grid_max_fk_difference_m':error,'human_adapter':adapter,'output_sha256':sha(out/'human_trace_50fps.npz'),'limitations':['No source overwrite','Rotations sampled before FK, not linear interpolation of world joints','No input fit-accuracy or training approval']}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
