"""Extend the validated hand-support construction to every low/slow 85_14 bout."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from scipy.ndimage import median_filter
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.trajectory_rates import generalized_rates
from scripts.prepare_k1_foot_material_anchors import hermite


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=Path,required=True);p.add_argument('--existing',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
    plan=json.loads(a.existing.read_text('utf-8'));xml=ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml';source=ROOT/plan['source'];assert plan['model_sha256']==sha(xml) and plan['source_sha256']==sha(source)
    with np.load(a.seed) as z:q=z['qpos_wxyz'].copy();indices=z['source_frame_indices']
    assert np.array_equal(indices,plan['source_frame_indices'])
    with np.load(source) as z:raw=z['markers'];labels=z['labels'].tolist()
    model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model);plane=PlaneGeometry(model);velocity,_=generalized_rates(q,.02)
    tasks=[t for t in plan['tasks'] if t['body'].endswith('_foot_link')];bouts=[b for b in plan['bouts'] if b['body'].endswith('_foot_link')]
    for side,prefix in [('left','L'),('right','R')]:
        xyz=np.stack([np.interp(indices,np.arange(len(raw)),raw[:,labels.index(prefix+'FIN'),k]) for k in range(3)],axis=1);wrist=np.stack([np.interp(indices,np.arange(len(raw)),raw[:,labels.index(prefix+'OWR'),k]) for k in range(3)],axis=1);sv=np.gradient(xyz,.02,axis=0)
        flag=(xyz[:,2]>=-.02)&(xyz[:,2]<.075)&(wrist[:,2]<.14)&(median_filter(abs(sv[:,2]),size=3)<.3)&(median_filter(np.linalg.norm(sv[:,:2],axis=1),size=3)<.25)
        ids=np.flatnonzero(flag);groups=[g for g in np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(g)>=5]
        name=side+'_hand_link';body=model.body(name).id;geoms=[g for g in plane.geoms if model.geom_bodyid[g]==body and (model.geom_contype[g] or model.geom_conaffinity[g])]
        for gi,group in enumerate(groups):
            start,end=int(group[0]),int(group[-1]);same=next((b for b in plan['bouts'] if b['body']==name and b['frames']==[start,end]),None)
            if same:
                bouts.append(same);tasks.extend(t for t in plan['tasks'] if t['body']==name and max(0,start-6)<=t['frame']<=min(len(q)-1,end+6));continue
            overlap=next((b for b in plan['bouts'] if b['body']==name and max(start,b['frames'][0])<=min(end,b['frames'][1])),None)
            if overlap:sample=overlap['middle_frame'];local=np.array(overlap['local_point_m']);anchor=np.array(overlap['target_anchor_world_m']);height=overlap['seed_mid_surface_height_m']
            else:
                sample=int(group[len(group)//2]);data.qpos[:]=q[sample];mujoco.mj_forward(model,data);height,point,g=min([(*plane.lowest(data,g),g) for g in geoms],key=lambda x:x[0]);local=data.xmat[body].reshape(3,3).T@(point-data.xpos[body]);anchor=point.copy();anchor[2]=.002
            during=[]
            for i in group:
                target=anchor.copy();target[:2]+=.6*(xyz[i,:2]-xyz[sample,:2]);during.append(dict(frame=int(i),body=name,local_point_m=local.tolist(),target_world_m=target.tolist(),confidence=1.,phase='support'))
            tasks.extend(during)
            def pv(i):
                data.qpos[:]=q[i];mujoco.mj_forward(model,data);point=data.xpos[body]+data.xmat[body].reshape(3,3)@local;jp=np.zeros((3,model.nv));mujoco.mj_jac(model,data,jp,None,point,body);return point.copy(),jp@velocity[i]
            pre=min(6,start);post=min(6,len(q)-1-end)
            if gi:pre=min(pre,max(0,(start-int(groups[gi-1][-1])-1)//2))
            if gi+1<len(groups):post=min(post,max(0,(int(groups[gi+1][0])-end-1)//2))
            for phase,count in [('approach',pre),('release',post)]:
                if not count:continue
                if phase=='approach':p0,v0=pv(start-count);p1,v1=np.array(during[0]['target_world_m']),np.r_[.6*sv[start,:2],0.]
                else:p0,v0=np.array(during[-1]['target_world_m']),np.r_[.6*sv[end,:2],0.];p1,v1=pv(end+count)
                for k in range(count):
                    u=k/count if phase=='approach' else (k+1)/count;i=start-count+k if phase=='approach' else end+k+1;target=hermite(p0,p1,v0,v1,u,count*.02);target[2]=max(.002,target[2]);gain=u*u*(3-2*u);gain=gain if phase=='approach' else 1-gain
                    tasks.append(dict(frame=i,body=name,local_point_m=local.tolist(),target_world_m=target.tolist(),confidence=max(.0001,gain),phase=phase))
            bouts.append(dict(body=name,frames=[start,end],time_s=[start/50,end/50],middle_frame=sample,local_point_m=local.tolist(),target_anchor_world_m=anchor.tolist(),seed_mid_surface_height_m=float(height),source_marker=prefix+'FIN'))
    assert len({(t['body'],t['frame']) for t in tasks})==len(tasks)
    plan.update(tasks=tasks,bouts=bouts,seed_sha256=sha(a.seed),source_plan_sha256=sha(a.existing),producer_sha256=sha(Path(__file__)),full_hand_policy='All low/slow source hand bouts; existing exact bouts retained; overlapping bout extended with same local point/world anchor; new bouts use midpoint physical material point; C1 transitions')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(plan,indent=2),encoding='utf-8');a.output.with_suffix('.producer.py').write_bytes(Path(__file__).read_bytes());print('Hand bouts',sum(b['body'].endswith('_hand_link') for b in bouts),'tasks',len(tasks))


if __name__=='__main__':main()
