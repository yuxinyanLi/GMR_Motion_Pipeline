"""88_05: validate marker evaluation against original embedded fit predictions.

Uses our geometric local-frame point transport, not imported MoSh code.
No fitting, IK, raw overwrite or promotion of candidate input.
"""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from audit_cmu88_input import sha,save
from motion_pipeline.source_marker_cache import cache_entry
import numpy as np
import smplx
import torch
from scipy.spatial import cKDTree


def frame(points):
    x=points[...,1,:]-points[...,0,:];x=x/np.linalg.norm(x,axis=-1,keepdims=True)
    z=np.cross(x,points[...,2,:]-points[...,0,:]);z=z/np.linalg.norm(z,axis=-1,keepdims=True)
    return np.stack([x,z,np.cross(x,z)],axis=-1)


def attachments(canonical,markers):
    _,near=cKDTree(canonical).query(markers,k=8)
    for i in range(len(near)):
        for k in range(2,8):
            p=canonical[near[i,[0,1,k]]]
            if np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))>1e-8:
                near[i,2]=near[i,k];break
        else:raise ValueError('Collinear attachment')
    ids=near[:,:3];p=canonical[ids];basis=frame(p)
    coefficients=np.einsum('mij,mi->mj',basis,markers-p[:,0])
    return ids,coefficients


def transport(vertices,ids,coefficients):
    p=vertices[:,ids];basis=frame(p)
    return p[:,:,0]+np.einsum('nmij,mj->nmi',basis,coefficients)


def main():
    out=ROOT/'evaluation/diagnostics/cmu88_marker_surface_v1';out.mkdir(exist_ok=False)
    source=ROOT/'projects/01_run_up_backflip/derived/cmu_88_05/timing_60fps_v1/88_05_stageii.npz'
    with np.load(source,allow_pickle=False) as z:a={k:z[k].copy() for k in ['poses','betas','trans','markers','labels','markers_latent','latent_labels']}
    names=a['labels'].tolist();latent=a['markers_latent'][[a['latent_labels'].tolist().index(n) for n in names]]
    cached_names=cache_entry(source,'labels_obs.npy');sim=cache_entry(source,'markers_sim.npy');obs=cache_entry(source,'markers_obs.npy')
    stored=np.full_like(a['markers'],np.nan);mask=np.zeros((149,len(names)),bool)
    for i,labels in enumerate(cached_names):
        cols=[names.index(n) for n in labels]
        assert np.array_equal(obs[i],a['markers'][i,cols])
        assert len(labels)==len(set(labels)) and sim[i].shape==obs[i].shape
        stored[i,cols]=sim[i];mask[i,cols]=True
    torch.set_num_threads(4)
    model=smplx.create(str(ROOT/'assets/body_models'),model_type='smplx',gender='male',ext='pkl',num_betas=16,use_pca=False,flat_hand_mean=True)
    model.eval();tensor=lambda v:torch.as_tensor(v,dtype=torch.float32)
    def verts(poses,trans):
        result=[]
        for start in range(0,len(poses),16):
            p=tensor(poses[start:start+16]);n=len(p)
            with torch.no_grad():
                r=model(betas=tensor(a['betas'])[None].expand(n,-1),global_orient=p[:,:3],body_pose=p[:,3:66],jaw_pose=p[:,66:69],
                    leye_pose=p[:,69:72],reye_pose=p[:,72:75],left_hand_pose=p[:,75:120],right_hand_pose=p[:,120:],
                    transl=tensor(trans[start:start+16]),expression=torch.zeros(n,10),return_verts=True)
            result.append(r.vertices.numpy())
        return np.concatenate(result).astype(float)
    original=verts(a['poses'],a['trans'])
    with np.load(ROOT/'evaluation/diagnostics/cmu88_input_refit_v2/trial_temporal_10p0.npz',allow_pickle=False) as z:trial=z['poses']
    candidate=verts(trial,a['trans'])
    variants={};predictions={};markers=['LELB','LFRM','LIWR','LOWR','LFIN'];cols=[names.index(n) for n in markers]
    for hands in ('flat','source_mean'):
        neutral=np.zeros((1,165))
        if hands=='source_mean':neutral[:,75:]=a['poses'][0,75:]
        canonical=verts(neutral,np.zeros((1,3)))[0]
        ids,coefs=attachments(canonical,latent)
        restore=transport(canonical[None],ids,coefs)[0]
        assert np.max(np.abs(restore-latent))<1e-12
        predicted=transport(original,ids,coefs);revised=transport(candidate,ids,coefs)
        delta=np.linalg.norm(predicted-stored,axis=-1)
        cached_error=np.linalg.norm(stored-a['markers'],axis=-1)
        metrics={}
        for label,points in [('source_surface',predicted),('candidate_surface',revised),('source_original_cache',stored)]:
            e=np.linalg.norm(points[32:70,cols]-a['markers'][32:70,cols],axis=-1)
            metrics[label]={'mean_m':float(np.nanmean(e)),'p95_m':float(np.nanpercentile(e,95)),'max_m':float(np.nanmax(e)),
                'per_marker_mean_m':dict(zip(markers,np.nanmean(e,axis=0).tolist()))}
        variants[hands]={'all_observed_cache_prediction_mean_difference_m':float(np.nanmean(delta)),
            'left_arm_cache_prediction_mean_difference_m':float(np.nanmean(delta[:,cols])),
            'left_arm_cache_prediction_max_difference_m':float(np.nanmax(delta[:,cols])),
            'window_metrics':metrics,'frame53_LOWR_original_cache_error_m':float(cached_error[53,names.index('LOWR')]),
            'attachment_vertices':ids.tolist(),'attachment_coefficients':coefs.tolist()}
        predictions[hands+'_source']=predicted;predictions[hands+'_candidate']=revised
        print(hands,json.dumps({k:v for k,v in variants[hands].items() if not k.startswith('attachment')}),flush=True)
    np.savez_compressed(out/'comparison.npz',**predictions,source_original_cache_m=stored,observed_markers_m=a['markers'],observed_mask=mask,marker_names=np.array(names))
    source_error=np.linalg.norm(stored-a['markers'],axis=-1)
    with (out/'original_cache_left_arm.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['source_frame','time_s']+[n+'_source_fit_error_m' for n in markers]);w.writerows([[i,i/60,*source_error[i,cols]] for i in range(149)])
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'code_sha256':sha(__file__),
        'source_sha256':sha(source),'cache_reader_sha256':sha(ROOT/'motion_pipeline/source_marker_cache.py'),
        'model_sha256':sha(ROOT/'assets/body_models/smplx/SMPLX_MALE.pkl'),'source_cache_observations_exactly_match_public_markers':True,
        'time':{'frames':149,'fps':60,'all_samples_retained':True},'coordinates':'Metres; source world axes; no coordinate transform',
        'hypothesis':'Nearest-vertex skinning may distort marker-error estimates; compare local surface frame transport directly to stored original fitting predictions.',
        'variants':variants,'reference':'https://github.com/nghorbani/moshpp/blob/main/src/moshpp/transformed_lm.py',
        'limitations':['Local-frame method and canonical hand choices not guaranteed to reproduce original fitting model exactly',
            'Embedded source predictions are evidence of fitting residual, not independent ground truth',
            'No pose refit, IK, overwrite, visualization or training'],
        'output_sha256':sha(out/'comparison.npz')}
    save(out/'report.json',result)


if __name__=='__main__':main()
