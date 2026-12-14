"""Check explicit linear-q / quaternion-SLERP subframe geometry, without editing motion."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from motion_pipeline.mesh_separation import MeshSeparation
from motion_pipeline.plane_geometry import PlaneGeometry


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('motion',type=Path);p.add_argument('--robot-model',type=Path);p.add_argument('--subdivisions',type=int,default=4);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    with np.load(args.motion,allow_pickle=False) as z:q=z['qpos_wxyz'];times=z['timestamps_s']
    xml=args.robot_model or ROOT/'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'
    model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model);separation=MeshSeparation(model);plane=PlaneGeometry(model)
    rotations=Slerp(np.arange(len(q)),Rotation.from_quat(q[:,3:7],scalar_first=True))
    minimum_floor=np.inf;minimum_self=np.inf;floor_at=None;self_at=None;negative_floor=[];negative_self=[];count=0;refine=set()
    for i in range(len(q)-1):
        for k in range(1,args.subdivisions):
            f=k/args.subdivisions;t=i+f;pose=(1-f)*q[i]+f*q[i+1];pose[3:7]=rotations(t).as_quat(scalar_first=True)
            data.qpos[:]=pose;mujoco.mj_forward(model,data);count+=1
            for g in plane.geoms:
                height,_=plane.lowest(data,g)
                if height<minimum_floor:minimum_floor=height;floor_at={'output_interval':i,'fraction':f,'body':model.body(int(model.geom_bodyid[g])).name}
                if height<-.001:negative_floor.append([i,f,g,height])
                if height<0:refine.add(i)
            _,_,dist,_,pair=separation.query(data,np.arange(model.nv),False)
            if dist<minimum_self:minimum_self=dist;self_at={'output_interval':i,'fraction':f,'geoms':pair}
            if dist<-.001:negative_self.append([i,f,dist,pair])
            if dist<0:refine.add(i)
    with args.motion.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    with Path(__file__).open('rb') as f:code=hashlib.file_digest(f,'sha256').hexdigest()
    result={'status':'sampled_interpolation_geometry_not_continuous_certificate','motion':str(args.motion),'motion_sha256':digest,'code_sha256':code,'robot_model':str(xml),'reference_fps':float(1/np.median(np.diff(times))),
        'subframe_interval_s':float(np.median(np.diff(times))/args.subdivisions),'geometry':'All visual meshes and enabled physical primitives against plane; physical proxies plus hand meshes for self separation',
        'interpolation':'Linear root xyz and hinges; shortest quaternion SLERP','subdivisions':args.subdivisions,'extra_samples':count,
        'all_mesh_min_height_m':minimum_floor,'floor_min_at':floor_at,'self_proxy_min_signed_distance_m':minimum_self,'self_min_at':self_at,
        'floor_below_minus1mm_samples':negative_floor,'self_below_minus1mm_samples':negative_self,'negative_distance_intervals':sorted(refine),
        'refinement_intervals_with_two_frame_neighbors':sorted({j for i in refine for j in range(max(0,i-2),min(len(q)-1,i+3))}),
        'limitations':['No proof between these subframe samples','Only original physical collision proxies plus hand meshes; no dynamics validation']}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k not in ['floor_below_minus1mm_samples','self_below_minus1mm_samples']},indent=2));print('violation sample counts',len(negative_floor),len(negative_self))


if __name__=='__main__':main()
