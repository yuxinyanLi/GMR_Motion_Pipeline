"""88_05 only: full left-arm marker refit, testing a squared observation loss.

Keeps the original observations and all non-left-arm parameters fixed.
Trials are diagnostic candidates, not independently verified human truth.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from audit_cmu88_input import sha, static_vids, steps, save
import numpy as np
import smplx
from smplx.lbs import batch_rodrigues, batch_rigid_transform
import torch
from scipy.spatial.transform import Rotation


def main():
    output = ROOT/'evaluation/diagnostics/cmu88_input_left_arm_v3'
    output.mkdir(exist_ok=False)
    audit_path = ROOT/'evaluation/diagnostics/cmu88_input_audit_v1/report.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    for path, digest in audit['input_hashes'].items():
        assert sha(ROOT/path) == digest, path
    source = ROOT/audit['source']
    with np.load(source,allow_pickle=False) as z:
        a = {k:z[k].copy() for k in ['poses','betas','trans','markers','labels','markers_latent','latent_labels']}
    labels = a['labels'].tolist(); vids = static_vids(source)
    torch.set_num_threads(4)
    model = smplx.create(str(ROOT/'assets/body_models'), model_type='smplx', gender='male', ext='pkl',
        num_betas=16,use_pca=False,flat_hand_mean=True)
    model.eval(); model.requires_grad_(False)
    tensor = lambda v: torch.as_tensor(v,dtype=torch.float32)
    shape = model.v_template + torch.einsum('vci,i->vc',model.shapedirs,tensor(a['betas']))
    rest_joints = torch.einsum('jv,vc->jc',model.J_regressor,shape)
    indices = torch.tensor([vids[n] for n in labels])
    points = tensor(a['markers_latent'][[a['latent_labels'].tolist().index(n) for n in labels]])
    directions = model.posedirs.reshape(486,-1,3)[:,indices].reshape(486,-1)
    skin = model.lbs_weights[indices]
    def sparse(pose):
        n=len(pose);rot=batch_rodrigues(pose.reshape(-1,3)).reshape(n,55,3,3)
        _,A=batch_rigid_transform(rot,rest_joints[None].expand(n,-1,-1),model.parents)
        v=points[None]+((rot[:,1:]-torch.eye(3)).reshape(n,-1)@directions).reshape(n,len(labels),3)
        v=torch.cat([v,torch.ones(n,len(labels),1)],dim=-1)
        return torch.einsum('nvkl,nvl->nvk',torch.einsum('vj,njkl->nvkl',skin,A),v)[:,:,:3]
    ids=np.arange(32,70);cols=np.array([48,49,50,54,55,56,60,61,62]);base=tensor(a['poses'][ids]);translation=tensor(a['trans'][ids])[:,None]
    marker_names=['LSHO','LUPA','LELB','LFRM','LIWR','LOWR','LFIN'];mi=[labels.index(n) for n in marker_names]
    obs=tensor(a['markers'][ids][:,mi]);parents=model.parents.numpy()
    def world_rotations(pose):
        result=[];local=pose.reshape(-1,55,3)
        for j,parent in enumerate(parents):
            r=Rotation.from_rotvec(local[:,j]);result.append(r if parent<0 else result[parent]*r)
        return result
    original_world=world_rotations(a['poses'])
    original_local_max=float(steps(a['poses'][:,60:63]).max())
    with torch.no_grad():
        baseline_pred=(sparse(base)+translation).numpy()
    baseline_error=np.linalg.norm(baseline_pred[:,mi]-a['markers'][ids][:,mi],axis=-1)
    trials={}
    for temporal in (.1,1.,10.):
        begin=time.perf_counter();delta=torch.zeros(len(ids)-2,9,requires_grad=True)
        opt=torch.optim.LBFGS([delta],lr=.5,max_iter=300,tolerance_grad=1e-7,line_search_fn='strong_wolfe')
        history=[]
        def assemble():
            p=base.clone();p[1:-1,cols]=p[1:-1,cols]+delta
            return p
        def closure():
            opt.zero_grad();p=assemble();pred=sparse(p)+translation
            data=(((pred[:,mi]-obs)/.02)**2).mean()
            r=batch_rodrigues(p[:,cols].reshape(-1,3)).reshape(len(ids),3,3,3)
            accel=(r[2:]-2*r[1:-1]+r[:-2]).square().mean()
            loss=data+temporal*accel+.002*delta.square().mean()
            loss.backward();history.append(float(loss.detach()));return loss
        opt.step(closure)
        with torch.no_grad():
            p=assemble();pred=(sparse(p)+translation).numpy()
        corrected=a['poses'].copy();corrected[np.ix_(ids[1:-1],cols)]=p.numpy()[1:-1,cols]
        error=np.linalg.norm(pred[:,mi]-a['markers'][ids][:,mi],axis=-1)
        world=world_rotations(corrected);wworld=np.degrees((world[20][:-1].inv()*world[20][1:]).magnitude())
        wrist_local=steps(corrected[:,60:63]);elbow_local=steps(corrected[:,54:57])
        n=len(ids)
        common=dict(betas=tensor(a['betas'])[None].expand(n,-1),global_orient=tensor(corrected[ids,:3]),
            body_pose=tensor(corrected[ids,3:66]),transl=tensor(a['trans'][ids]),
            left_hand_pose=tensor(corrected[ids,75:120]),right_hand_pose=tensor(corrected[ids,120:165]),
            jaw_pose=tensor(corrected[ids,66:69]),leye_pose=tensor(corrected[ids,69:72]),reye_pose=tensor(corrected[ids,72:75]),
            expression=torch.zeros(n,10),return_verts=False)
        with torch.no_grad():
            body=model(**common).joints[:,:22].numpy()
            common['body_pose']=tensor(a['poses'][ids,3:66]);oldbody=model(**common).joints[:,:22].numpy()
        bodychange=np.linalg.norm(body-oldbody,axis=-1)
        unchanged=[j for j in range(22) if j not in (18,20)]
        assert np.max(bodychange[:,unchanged])<1e-6
        label=str(temporal).replace('.','p')
        np.savez_compressed(output/f'trial_temporal_{label}.npz',poses=corrected,source_indices=ids,
            predicted_markers_m=pred,marker_names=np.array(labels),left_arm_residual_m=error,
            wrist_local_steps_deg=wrist_local,wrist_world_steps_deg=wworld)
        trials[label]={'temporal_cost':temporal,'max_iterations':300,'function_evaluations':len(history),'loss_final':history[-1],
            'elapsed_s':round(time.perf_counter()-begin,3),'wrist_local_max_deg':float(wrist_local.max()),
            'wrist_world_max_deg':float(wworld.max()),'wrist_local_60_61_deg':float(wrist_local[60]),
            'elbow_local_max_deg':float(elbow_local.max()),'marker_mean_error_m':float(error.mean()),
            'marker_p95_error_m':float(np.percentile(error,95)),
            'marker_peak_error_m':float(error.max()),'per_marker_mean_error_m':dict(zip(marker_names,error.mean(axis=0).tolist())),
            'human_wrist_max_position_change_m':float(bodychange[:,20].max()),
            'max_other_body_position_change_m':float(bodychange[:,unchanged].max()),
            'wrist_peak_pair':int(wrist_local.argmax()),'acceptance':'not_automatically_accepted'}
        print(label,json.dumps(trials[label]),flush=True)
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'code_sha256':sha(__file__),
        'parent_audit':str(audit_path.relative_to(ROOT)),'parent_audit_sha256':sha(audit_path),
        'input_hashes':audit['input_hashes'],'time':audit['time'],'conventions':audit['conventions'],
        'baseline':{'marker_mean_error_m':float(baseline_error.mean()),'marker_p95_error_m':float(np.percentile(baseline_error,95)),
            'per_marker_mean_error_m':dict(zip(marker_names,baseline_error.mean(axis=0).tolist())),
            'wrist_local_max_deg':original_local_max},'trials':trials,
        'policy':{'changed_source_frames':[33,68],'changed_full_pose_columns':cols.tolist(),
            'fixed_endpoints':[32,69],'same_initialization_for_all_trials':True,
            'source_pose_prior':.002,'data_term':'Squared coordinate error, scale .02m; all seven left-arm markers',
            'marker_model':audit['marker_model'],'temporal':'Second matrix differences of shoulder/elbow/wrist local rotations'},
        'limitations':['In-sample approximate marker fitting; no independent truth or original MoSh refit',
            'Not a robot result; no ground/contact, collision or dynamics approval',
            'No other motion was read or altered; no automatic candidate selection']}
    result['output_hashes']={p.name:sha(p) for p in output.glob('*.npz')}
    save(output/'report.json',result)


if __name__=='__main__':
    main()
