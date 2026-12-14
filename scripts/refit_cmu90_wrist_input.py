"""Validate surface-marker transport, then fit only 90_19's right wrist.

All source samples and all other pose parameters remain fixed. Marker fitting
is an input experiment; it is not proof of human truth or robot trainability.
"""
import argparse,hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np,torch,smplx
from scipy.spatial.transform import Rotation
from smplx.lbs import batch_rodrigues
from motion_pipeline.surface_markers import SurfaceMarkers
from audit_cmu88_input import static_vids


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--include-elbow',action='store_true');p.add_argument('--temporal-costs',type=float,nargs='+',default=[0.,1.]);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    source=ROOT/'projects/01_run_up_backflip/motions/90_19_stageii.npz';weight=ROOT/'assets/body_models/smplx/SMPLX_MALE.pkl'
    with np.load(source,allow_pickle=False) as z:data={k:z[k].copy() for k in ['poses','betas','trans','markers','labels','latent_labels','markers_latent','markers_sim']}
    names=data['labels'].tolist();latent=data['latent_labels'].tolist();order=[latent.index(n) for n in names]
    observed=data['markers'];stored=data['markers_sim'][:,order];vids=static_vids(source)
    torch.set_num_threads(4);model=smplx.create(str(ROOT/'assets/body_models'),model_type='smplx',gender='male',ext='pkl',num_betas=16,use_pca=False,flat_hand_mean=True).double();model.requires_grad_(False)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64);beta=tensor(data['betas']);hands=tensor(data['poses'][0,75:])
    assert np.allclose(data['poses'][:,75:],data['poses'][0,75:])
    with torch.no_grad():canonical=model(betas=beta[None],left_hand_pose=hands[:45][None],right_hand_pose=hands[45:][None],expression=torch.zeros(1,10,dtype=torch.float64)).vertices[0]
    markers=SurfaceMarkers(model,beta,canonical,tensor(data['markers_latent'][order]));pred=[]
    with torch.no_grad():
        for begin in range(0,len(observed),32):pred.append(markers(tensor(data['poses'][begin:begin+32]),tensor(data['trans'][begin:begin+32])).numpy())
    predicted=np.concatenate(pred);reproduction=np.linalg.norm(predicted-stored,axis=2)
    right_names=['RSHO','RUPA','RELB','RFRM','RIWR','ROWR','RFIN'];right=[names.index(n) for n in right_names]
    # Gate chosen before fitting: source simulator reproduction must be within
    # 2mm on every right-arm marker over the entire original sequence.
    verified=bool(reproduction[:,right].max()<.002)
    np.savez_compressed(a.output/'baseline.npz',predicted_markers_m=predicted,marker_names=np.array(names),source_indices=np.arange(len(observed)))
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'question':'Can a validated source-marker model improve wrist continuity without increasing observed-marker error?',
        'input_hashes':{str(x.relative_to(ROOT)):sha(x) for x in [source,weight,Path(__file__).resolve(),ROOT/'motion_pipeline/surface_markers.py']},
        'source_model_reference':'https://github.com/nghorbani/moshpp/blob/main/src/moshpp/transformed_lm.py',
        'reference_blob_sha':'15efe8e465f0a10bba5b213cb62382d8efdaadb9','reconstruction':'Independent three-vertex surface-frame transport; canonical hands use source fixed hand mean; no external MoSh code executed',
        'nearest_vertex_agreement_count':sum(int(markers.anchors[i,0]==vids[n]) for i,n in enumerate(names)),
        'reproduction_gate':{'right_arm_all_samples_max_m':.002,'passed':verified},
        'stored_simulator_reproduction':{'mean_m':float(reproduction.mean()),'max_m':float(reproduction.max()),'per_marker_max_m':dict(zip(names,reproduction.max(axis=0).tolist()))},
        'conventions':{'length':'m','rotation':'source local axis-angle; optimized right-multiplied SO(3) increments','world':'source Z-up; no axis change'},
        'time':{'source_fps':120,'source_frames':len(observed),'fit_window_inclusive':[760,804],'changed_frames':[761,803],'fixed_endpoints':[760,804]},'trials':{},'training_eligible':False}
    if not verified:
        result['status']='marker_reproduction_failed_no_refit_performed'
        (a.output/'report.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['reproduction_gate']));return
    ids=np.arange(760,805);base=tensor(data['poses'][ids]);trans=tensor(data['trans'][ids]);obs=tensor(observed[ids][:,right]);n=len(ids)
    rotations=batch_rodrigues(base.reshape(-1,3)).reshape(n,55,3,3)
    global_rot=[]
    for j,parent in enumerate(model.parents.tolist()):global_rot.append(rotations[:,j] if parent<0 else global_rot[parent]@rotations[:,j])
    selected=[19,21] if a.include_elbow else [21]
    assert int(model.parents[21])==19 and int(model.parents[19])==17
    original_local={j:rotations[:,j].detach() for j in selected}
    def wrist_world(local):
        return (global_rot[17].detach()@local[19]@local[21]) if a.include_elbow else (global_rot[19].detach()@local[21])
    olderror=np.linalg.norm(predicted[ids][:,right]-observed[ids][:,right],axis=2)
    baseline_world=global_rot[21].detach()
    def steps(r):
        v=Rotation.from_matrix(np.asarray(r));return np.degrees((v[1:]*v[:-1].inv()).magnitude())
    # Compare both native120Hz and retained60Hz intervals, including fixed boundaries.
    result['baseline']={'right_arm_marker_mean_m':float(olderror.mean()),'right_arm_marker_p95_m':float(np.percentile(olderror,95)),
        'wrist120_max_step_deg':float(steps(baseline_world.numpy()).max()),'wrist60_max_step_deg':float(steps(baseline_world.numpy()[::2]).max()),
        'wrist782_784_step_deg':float(np.degrees((Rotation.from_matrix(baseline_world[24])*Rotation.from_matrix(baseline_world[22]).inv()).magnitude()))}
    result['baseline']['elbow60_max_step_deg']=float(steps(global_rot[19].numpy()[::2]).max())
    for temporal in a.temporal_costs:
        if temporal<0:raise ValueError('Temporal cost must be nonnegative')
        label='observations_only' if temporal==0 else f'observations_temporal{temporal:g}'
        delta=torch.zeros(n-2,len(selected)*3,dtype=torch.float64,requires_grad=True);optimizer=torch.optim.LBFGS([delta],lr=.5,max_iter=250,line_search_fn='strong_wolfe',tolerance_grad=1e-8);history=[]
        def assemble():
            pad=torch.cat([torch.zeros(1,len(selected)*3,dtype=torch.float64),delta,torch.zeros(1,len(selected)*3,dtype=torch.float64)]).reshape(n,len(selected),3)
            return {j:original_local[j]@batch_rodrigues(pad[:,k]) for k,j in enumerate(selected)}
        def closure():
            optimizer.zero_grad();local=assemble();pred=markers(base,trans,local);world=wrist_world(local)
            data_loss=(((pred[:,right]-obs)/.01)**2).mean();acc=(world[2:]-2*world[1:-1]+world[:-2]).square().mean()
            loss=data_loss+temporal*acc+.001*delta.square().mean();loss.backward();history.append(float(loss.detach()));return loss
        optimizer.step(closure)
        with torch.no_grad():local=assemble();pred=markers(base,trans,local).numpy();world=wrist_world(local).numpy()
        corrected=data['poses'].copy()
        for j in selected:corrected[ids[1:-1],j*3:j*3+3]=Rotation.from_matrix(local[j].numpy()[1:-1]).as_rotvec()
        fixed=[j for j in range(165) if j//3 not in selected]
        assert np.array_equal(corrected[:,fixed],data['poses'][:,fixed])
        assert np.array_equal(corrected[:761],data['poses'][:761]) and np.array_equal(corrected[804:],data['poses'][804:])
        error=np.linalg.norm(pred[:,right]-observed[ids][:,right],axis=2)
        metrics={'temporal_cost':temporal,'optimizer_evaluations':len(history),'right_arm_marker_mean_m':float(error.mean()),'right_arm_marker_p95_m':float(np.percentile(error,95)),
            'per_marker_mean_m':dict(zip(right_names,error.mean(axis=0).tolist())), 'wrist120_max_step_deg':float(steps(world).max()),'wrist60_max_step_deg':float(steps(world[::2]).max()),
            'wrist782_784_step_deg':float(np.degrees((Rotation.from_matrix(world[24])*Rotation.from_matrix(world[22]).inv()).magnitude())),
            'max_wrist_local_correction_deg':float(np.degrees(Rotation.from_matrix(original_local[21].numpy().transpose(0,2,1)@local[21].numpy()).magnitude()).max()),
            'changed_joints':selected,
            'status':'input_research_candidate_not_ground_truth','training_eligible':False}
        elbow=(global_rot[17].detach()@local[19]).numpy() if a.include_elbow else global_rot[19].numpy()
        metrics['elbow60_max_step_deg']=float(steps(elbow[::2]).max())
        np.savez_compressed(a.output/(label+'.npz'),poses=corrected,source_indices=ids,predicted_markers_m=pred,marker_names=np.array(names),right_arm_residual_m=error)
        result['trials'][label]=metrics;print(label,json.dumps(metrics),flush=True)
    result['status']='validated_marker_model_and_local_wrist_candidates';result['changed_joints']=selected;result['limitations']=['Reproduction validates numerical compatibility with supplied fit, not correctness of observed markers.','Candidate is fitted in-sample; no independent wrist-orientation truth.','Only selected joints change in761..803; no source overwrite, robot correction or training approval.','Temporal term applies at native120Hz and is an input-estimation regularizer, not a change to paper robot IK.']
    result['output_hashes']={x.name:sha(x) for x in a.output.glob('*.npz')}
    (a.output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':main()
