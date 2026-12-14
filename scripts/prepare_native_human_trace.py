"""Recompute FK on every original native sample; no interpolation or pose edit."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from motion_pipeline.smplx_adapter import load_human_frames


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output=a.output.resolve()
    r=json.loads((a.parent/'report.json').read_text(encoding='utf-8'));source=Path(r['source_path']);assert sha(source)==r['source']['sha256']
    owner=source.parent.parent/'derived'/r['source']['motion_id'].replace(':','_');assert a.output.is_relative_to(owner);a.output.mkdir(parents=True,exist_ok=False)
    with np.load(source,allow_pickle=False) as z:n=len(z['root_orient']);fps=float(z['mocap_frame_rate']);gender=str(z['gender'].item())
    torch.set_num_threads(4);spec=json.loads((ROOT/'configs/models.local.json').read_text(encoding='utf-8'))['smplx'];idx=np.arange(n)
    _,hp,hq,names,parents,adapter=load_human_frames(source,spec,ROOT,idx)
    with np.load(a.parent/'trace.npz',allow_pickle=False) as z:
        old_idx=z['source_frame_indices'].astype(int);error=float(np.abs(hp[old_idx]-z['human_positions_m']).max());assert names==z['human_joint_names'].tolist() and error<2e-6
    trace=a.output/'human_trace.npz';np.savez_compressed(trace,timestamps_s=idx/fps,source_frame_indices=idx,human_positions_m=hp,human_quaternions_wxyz=hq,human_joint_names=np.array(names),human_parents=parents)
    files=[source,ROOT/f'assets/body_models/smplx/SMPLX_{gender.upper()}.pkl',ROOT/'motion_pipeline/smplx_adapter.py',Path(__file__).resolve()]
    manifest={'status':'native_source_sampling_no_pose_modification','motion_id':r['source']['motion_id'],'grid_policy':'native_source_grid','original_source_sha256':sha(source),'human_source':str(source.relative_to(ROOT)),
        'human_trace':str(trace.relative_to(ROOT)),'human_trace_sha256':sha(trace),'input_hashes':{str(x.relative_to(ROOT)):sha(x) for x in files},'human_adapter':adapter,
        'time':{'source_fps':fps,'output_fps':fps,'frames':n,'timestamp_span_s':(n-1)/fps,'timing_status':r['time']['timing_status']},
        'verification':{'shared_sample_max_position_difference_m':error,'no_pose_edit':True,'no_interpolation':True},'training_eligible':False,
        'limitations':['More frames can improve sequential solver initialization but do not automatically lower physical angular speed.','Native rate uses declared metadata; independent clock verification is a separate task.']}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(json.dumps(manifest['verification']))


if __name__=='__main__':main()
