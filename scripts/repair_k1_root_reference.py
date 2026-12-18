"""Convex root-translation repair with exact sampled ground/support bounds.

Controls compare unchanged vs source-pelvis-prior root orientations. The entire
joint trajectory is fixed. Centroidal smoothing is necessary-condition work,
not a complete motor/contact feasibility certificate.
"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np,osqp
from scipy import sparse
from scipy.spatial.transform import Rotation,Slerp
from motion_pipeline.temporal_ik import derivative_operators
from motion_pipeline.plane_geometry import PlaneGeometry


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output=a.output.resolve();a.seed_dir=a.seed_dir.resolve()
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'producer.py').write_bytes(Path(__file__).read_bytes())
    items=json.loads((ROOT/'data/indexes/retargeting/run_20261217_k1_pair_geometry_review_v1/manifest.json').read_text('utf-8'))['references'];reports=[]
    for item in items:
        clip=item['motion_id'].replace(':','_');parent=(ROOT/item['reference']).parent.parent
        with np.load(a.seed_dir/clip/'motion.npz') as z:q=z['qpos_wxyz'].astype(float);times=z['timestamps_s'];source=z['source_frame_indices'];names=z['joint_names']
        with np.load(parent/'trace.npz') as z:
            hn=z['human_joint_names'].tolist();humanq=z['human_quaternions_wxyz'][:,hn.index('pelvis')];targetxyz=z['scaled_target_positions_m'][:,z['scaled_target_names'].tolist().index('pelvis')]
        mapping=json.loads((parent/'mapping.json').read_text('utf-8'));offset=mapping['ik_match_table2']['Trunk'][4]
        targetrot=Rotation.from_quat(humanq,scalar_first=True)*Rotation.from_quat(offset,scalar_first=True)
        originalrot=Rotation.from_quat(q[:,3:7],scalar_first=True);relative=(originalrot.inv()*targetrot).as_rotvec()
        xml=ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml';m=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(m);olddata=mujoco.MjData(m);plane=PlaneGeometry(m)
        physical=[g for g in plane.geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
        n=len(q);D1,D2=derivative_operators(n,3,.02);I=sparse.eye(n*3,format='csc');W=sparse.diags(np.tile([2.,2.,0.],n),format='csc')
        ts=np.arange((n-1)*4+1)/200;oldrots=Slerp(times,originalrot)(ts)
        for fraction in [0.,.5,1.]:
            delta=relative*fraction;length=np.linalg.norm(delta,axis=1);delta*=np.minimum(1.,.25/np.maximum(length,1e-12))[:,None]
            rot=originalrot*Rotation.from_rotvec(delta);qq=q.copy();qq[:,3:7]=rot.as_quat(scalar_first=True);dense_rot=Slerp(times,rot)(ts)
            c=[]
            for pose in qq:
                data.qpos[:]=pose;mujoco.mj_forward(m,data);c.append(data.subtree_com[1]-pose[:3])
            c=np.array(c);rows=[];cols=[];vals=[];lower=[];upper=[];flights=[]
            for k,t in enumerate(ts):
                i=min(k//4,n-2);f=(k-i*4)/4;pose=(1-f)*qq[i]+f*qq[i+1];pose[3:7]=dense_rot[k].as_quat(scalar_first=True)
                oldpose=(1-f)*q[i]+f*q[i+1];oldpose[3:7]=oldrots[k].as_quat(scalar_first=True)
                olddata.qpos[:]=oldpose;mujoco.mj_forward(m,olddata);data.qpos[:]=pose;mujoco.mj_forward(m,data)
                minz=min(plane.lowest(data,g)[0] for g in plane.geoms);support=[]
                for body in np.unique(m.geom_bodyid[physical]):
                    geoms=[g for g in physical if m.geom_bodyid[g]==body]
                    if min(plane.lowest(olddata,g)[0] for g in geoms)<.015:
                        support.append(min(plane.lowest(data,g)[0] for g in geoms))
                row=len(lower);rows.extend([row,row]);cols.extend([i*3+2,(i+1)*3+2]);vals.extend([1-f,f])
                lower.append(pose[2]+.0001-minz);upper.append(pose[2]+.015-max(support) if support else np.inf)
                if k%4==0 and not support:flights.append(k//4)
            G=sparse.csc_matrix((vals,(rows,cols)),shape=(len(lower),n*3))
            smooth=.0002;P=I+W+smooth*(D2.T@D2)+.002*(D1.T@D1)
            linear=-q[:,:3].ravel()-W@targetxyz.ravel()+smooth*D2.T@(D2@c.ravel())
            # Unsupported samples softly prefer ballistic COM acceleration.
            selected=[i-1 for i in flights if 1<=i<n-1]
            if selected:
                rr=np.array([[i*3+j for j in range(3)] for i in selected]).ravel();F=D2[rr]
                desired=np.tile([0.,0.,-9.81],len(selected))-F@c.ravel()
                P=P+.01*(F.T@F);linear=linear-.01*F.T@desired
            A=sparse.vstack([I,G],format='csc');lo=np.r_[q[:,:3].ravel()-.15,lower];hi=np.r_[q[:,:3].ravel()+.15,upper]
            record=dict(motion_id=item['motion_id'],orientation_fraction=fraction,parent_reference=item['reference'],seed_sha256=hashlib.sha256((a.seed_dir/clip/'motion.npz').read_bytes()).hexdigest(),
                method='Full root XYZ convex repair, source pelvis XY prior, COM smoothness, exact sampled ground/support bounds',
                orientation_cap_rad=.25,position_delta_bound_m=.15,geometry_samples=len(ts),source_contact_hypothesis='Preserve each originally near-ground body below15mm; not measured support')
            if np.any(lo>hi):record.update(status='inconsistent_ground_support_bounds');reports.append(record);continue
            solver=osqp.OSQP();solver.setup(P=sparse.triu(P,format='csc'),q=linear,A=A,l=lo,u=hi,eps_abs=1e-6,eps_rel=1e-6,max_iter=100000,polishing=True,verbose=False)
            answer=solver.solve();record.update(qp_status=answer.info.status,primal_residual=float(answer.info.prim_res))
            if answer.info.status_val not in [1,2]:record.update(status='QP_failed');reports.append(record);continue
            qq[:,:3]=answer.x.reshape(n,3)
            dest=a.output/(clip+'_r'+str(fraction).replace('.',''));dest.mkdir()
            np.savez_compressed(dest/'motion.npz',qpos_wxyz=qq,timestamps_s=times,source_frame_indices=source,joint_names=names)
            acc=np.diff(qq[:,:3],n=2,axis=0)/.02**2
            record.update(status='candidate_needs_geometry_force_audit',motion=str((dest/'motion.npz').relative_to(ROOT)),
                root_acceleration_component_peak_m_s2=float(abs(acc).max()),root_position_max_change_m=float(abs(qq[:,:3]-q[:,:3]).max()),
                root_orientation_max_change_deg=float(np.rad2deg(np.linalg.norm(delta,axis=1)).max()),joints_unchanged=True,training_eligible=False)
            (dest/'report.json').write_text(json.dumps(record,indent=2),encoding='utf-8');reports.append(record);print(json.dumps(record),flush=True)
    (a.output/'report.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')


if __name__=='__main__':main()
