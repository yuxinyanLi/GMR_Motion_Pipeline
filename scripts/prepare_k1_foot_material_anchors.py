"""Add source-specific low/slow foot material anchors to the 85_14 hand plan."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from scipy.ndimage import median_filter
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.trajectory_rates import generalized_rates


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def hermite(p0,p1,v0,v1,u,dt):
    return (2*u**3-3*u**2+1)*p0+(u**3-2*u**2+u)*dt*v0+(-2*u**3+3*u**2)*p1+(u**3-u**2)*dt*v1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=Path,required=True);p.add_argument('--hands',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--foot-start',type=float,default=21.64);p.add_argument('--preserve-existing',action='store_true');a=p.parse_args()
    assert not a.output.exists()
    plan=json.loads(a.hands.read_text('utf-8'));assert plan['motion_id']=='cmu:85_14'
    xml=ROOT/'third_party/GMR/assets/booster_k1/K1_serial.xml';source=ROOT/plan['source']
    assert sha(xml)==plan['model_sha256'] and sha(source)==plan['source_sha256']
    with np.load(a.seed,allow_pickle=False) as z:q=z['qpos_wxyz'].copy();indices=z['source_frame_indices'];times=z['timestamps_s']
    assert np.array_equal(indices,plan['source_frame_indices'])
    with np.load(source,allow_pickle=False) as z:raw=z['markers'];labels=z['labels'].tolist()
    model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model);plane=PlaneGeometry(model);velocity,_=generalized_rates(q,.02)
    tasks=[t for t in plan['tasks'] if a.preserve_existing or t['body'].endswith('_hand_link')];bouts=[b for b in plan['bouts'] if a.preserve_existing or b['body'].endswith('_hand_link')]
    for side,prefix in [('left','L'),('right','R')]:
        xyz=np.stack([np.interp(indices,np.arange(len(raw)),raw[:,labels.index(prefix+'MT5'),k]) for k in range(3)],axis=1);sv=np.gradient(xyz,.02,axis=0)
        flag=(xyz[:,2]>=-.02)&(xyz[:,2]<.075)&(median_filter(abs(sv[:,2]),size=3)<.5)&(median_filter(np.linalg.norm(sv[:,:2],axis=1),size=3)<.25)&(times>=a.foot_start)
        ids=np.flatnonzero(flag);groups=[g for g in np.split(ids,np.where(np.diff(ids)>1)[0]+1) if len(g)>=5]
        body=model.body(side+'_foot_link').id;geoms=[g for g in plane.geoms if model.geom_bodyid[g]==body and (model.geom_contype[g] or model.geom_conaffinity[g])]
        for gi,group in enumerate(groups):
            start,end=int(group[0]),int(group[-1]);sample=end if end==len(q)-1 else int(group[len(group)//2])
            if a.preserve_existing and any(b['body']==side+'_foot_link' and b['frames']==[start,end] for b in bouts):continue
            data.qpos[:]=q[sample];mujoco.mj_forward(model,data);height,point,g=min([(*plane.lowest(data,g),g) for g in geoms],key=lambda x:x[0]);local=data.xmat[body].reshape(3,3).T@(point-data.xpos[body]);anchor=point.copy();anchor[2]=.002
            during=[]
            for i in group:
                target=anchor.copy();target[:2]+=.6*(xyz[i,:2]-xyz[sample,:2]);during.append(dict(frame=int(i),body=side+'_foot_link',local_point_m=local.tolist(),target_world_m=target.tolist(),confidence=1.,phase='support'))
            def pv(i):
                data.qpos[:]=q[i];mujoco.mj_forward(model,data);point=data.xpos[body]+data.xmat[body].reshape(3,3)@local;jp=np.zeros((3,model.nv));mujoco.mj_jac(model,data,jp,None,point,body);return point.copy(),jp@velocity[i]
            if end==len(q)-1:
                endpoint,ev=pv(end-1);origin=np.array(during[-7]['target_world_m']);ov=np.r_[.6*sv[end-6,:2],0.]
                for k in range(6):
                    during[-7+k]['target_world_m']=hermite(origin,endpoint,ov,ev,k/5,.1).tolist()
                during[-1]['target_world_m']=pv(end)[0].tolist()
            tasks.extend(during)
            pre=min(6,start-(int(groups[gi-1][-1])+1) if gi else start)
            post=min(6,int(groups[gi+1][0])-end-1 if gi+1<len(groups) else len(q)-1-end)
            if gi:pre=min(pre,max(0,(start-int(groups[gi-1][-1])-1)//2))
            if gi+1<len(groups):post=min(post,max(0,(int(groups[gi+1][0])-end-1)//2))
            first,last=np.array(during[0]['target_world_m']),np.array(during[-1]['target_world_m'])
            for phase,count in [('approach',pre),('release',post)]:
                if not count:continue
                if phase=='approach':p0,v0=pv(start-count);p1,v1=first,np.r_[.6*sv[start,:2],0.]
                else:p0,v0=last,np.r_[.6*sv[end,:2],0.];p1,v1=pv(end+count)
                for k in range(count):
                    u=k/count if phase=='approach' else (k+1)/count;i=start-count+k if phase=='approach' else end+k+1;target=hermite(p0,p1,v0,v1,u,count*.02);target[2]=max(.002,target[2]);weight=u*u*(3-2*u);weight=weight if phase=='approach' else 1-weight
                    tasks.append(dict(frame=i,body=side+'_foot_link',local_point_m=local.tolist(),target_world_m=target.tolist(),confidence=max(.0001,weight),phase=phase))
            bouts.append(dict(body=side+'_foot_link',frames=[start,end],time_s=[start/50,end/50],samples=len(group),middle_frame=sample,local_point_m=local.tolist(),target_anchor_world_m=anchor.tolist(),seed_mid_surface_height_m=float(height),source_marker=prefix+'MT5'))
    assert len({(t['body'],t['frame']) for t in tasks})==len(tasks)
    plan.update(tasks=tasks,bouts=bouts,seed_sha256=sha(a.seed),foot_start_s=a.foot_start,foot_input_plan_sha256=sha(a.hands),upstream_anchor_producer_sha256=plan.get('producer_sha256'),foot_policy='Low/slow MT5 hypotheses: z<75mm, vertical speed<0.5m/s, horizontal speed<0.25m/s, >=5 samples; C1 approach/release; preserve last two saved poses for terminal bouts',producer_sha256=sha(Path(__file__)))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(plan,indent=2),encoding='utf-8');a.output.with_suffix('.producer.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps([(b['body'],b['time_s']) for b in bouts],indent=2))


if __name__=='__main__':main()
