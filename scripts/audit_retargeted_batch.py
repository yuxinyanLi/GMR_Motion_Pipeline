"""Audit classified exports against sources, frozen inputs, FK and GMR PKL format."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle

import mujoco
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batch',type=Path)
    p.add_argument('--require-previews',action='store_true')
    a=p.parse_args()
    inputs=json.loads((a.batch/'inputs.json').read_text(encoding='utf-8'))
    rows=json.loads((a.batch/'index.json').read_text(encoding='utf-8'))
    assert len(rows)==len(inputs['assignments'])
    for name,digest in inputs['input_hashes'].items():
        assert sha(PROJECT/name)==digest, f'Current input changed: {name}'
        snapshot=a.batch/'input_snapshot'/name
        if snapshot.exists(): assert sha(snapshot)==digest, f'Snapshot hash mismatch: {name}'
    checked_inputs=dict(inputs['input_hashes'])
    source_lookup={(v['category'],v['source']['motion_id']):v for v in inputs['assignments']}
    model_specs=json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    model=mujoco.MjModel.from_xml_path(str(PROJECT/model_specs['robots']['unitree_g1']['mjcf']))
    data=mujoco.MjData(model)
    joint_ids=np.array([j for j in range(model.njnt) if model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_FREE])
    expected_names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,int(j)) for j in joint_ids]
    limits=model.jnt_range[joint_ids]; limited=model.jnt_limited[joint_ids].astype(bool)
    unique, previews, all_frames, bytes_total = {}, 0, 0, 0
    max_limit=0.; max_fk=0.; review_queue=[]; seen=set()
    for row in rows:
        assignment_key=(row['category'],row['motion_id'])
        assert assignment_key not in seen
        seen.add(assignment_key)
        source=source_lookup[assignment_key]
        assert row['status']=='exported', f'Incomplete action: {assignment_key}'
        assert row['quality_status']=='pending_review' and row['label_status']=='unreviewed'
        assert sha(PROJECT/source['project_source'])==row['source_sha256']==source['source']['sha256']
        folder=PROJECT/row['output_dir']
        expected_prefix=PROJECT/'projects'/row['category']/'outputs/unitree_g1'/row['motion_id'].replace(':','_')
        assert folder.parent.resolve()==expected_prefix.resolve(), f'Misclassified directory: {folder}'
        integrity=json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
        for name,digest in integrity.items():
            assert sha(folder/name)==digest, f'Output changed: {folder/name}'
            bytes_total+=(folder/name).stat().st_size
        category=json.loads((folder/'category.json').read_text(encoding='utf-8'))
        assert category['category']==row['category'] and category['source']['sha256']==row['source_sha256']
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        for name,digest in report['input_hashes'].items():
            # Shared model weights were hashed above; hash per-clip configs once.
            normalized=Path(name).as_posix()
            if normalized not in checked_inputs:
                checked_inputs[normalized]=sha(PROJECT/name)
            assert checked_inputs[normalized]==digest, f'Run input changed: {name}'
        preview=folder/'preview/preview.json'
        if preview.exists():
            meta=json.loads(preview.read_text(encoding='utf-8'))
            assert meta['trace_sha256']==sha(folder/'trace.npz')
            assert meta['report_sha256']==sha(folder/'report.json')
            assert meta['source_motion']==row['motion_id']
            for name,digest in meta['files_sha256'].items():
                assert sha(preview.parent/name)==digest, f'Preview changed: {preview.parent/name}'
            previews+=1
        elif a.require_previews:
            raise ValueError(f'Missing preview: {folder}')
        digest=row['source_sha256']
        signature=(sha(folder/'robot_motion.npz'),sha(folder/'robot_motion.pkl'),sha(folder/'trace.npz'))
        if digest in unique:
            assert unique[digest]['output_hashes']==signature, 'Category copies differ'
            continue
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            q=z['qpos_wxyz']; t=z['timestamps_s']; indices=z['source_frame_indices']
            stored_fk=z['robot_positions_m']; joints=z['robot_joint_names'].tolist()
            assert all(np.isfinite(z[k]).all() for k in ('qpos_wxyz','timestamps_s','human_positions_m',
                'human_quaternions_wxyz','robot_positions_m','scaled_target_positions_m'))
        n=int(source['source']['frames']); src_fps=float(source['source']['fps'])
        fps=float(report['time']['target_fps']); stride=int(src_fps/fps)
        assert q.shape==(len(range(0,n,stride)),36)
        assert np.array_equal(indices,np.arange(0,n,stride))
        assert np.array_equal(t,indices/src_fps) and np.allclose(np.diff(t),1/fps,atol=1e-9)
        assert joints==expected_names and np.max(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1))<1e-6
        with np.load(folder/'robot_motion.npz',allow_pickle=False) as z:
            assert np.array_equal(z['qpos_wxyz'],q) and z['joint_names'].tolist()==joints
            assert np.array_equal(z['root_pos'],q[:,:3]) and np.array_equal(z['dof_pos'],q[:,7:])
            assert np.array_equal(z['root_quat_wxyz'],q[:,3:7])
            assert np.array_equal(z['root_quat_xyzw'],q[:,[4,5,6,3]])
            assert np.array_equal(z['timestamps_s'],t) and np.array_equal(z['source_frame_indices'],indices)
            assert float(z['fps'])==fps
        # Only load our own just-generated, integrity-verified PKL files.
        with (folder/'robot_motion.pkl').open('rb') as f: legacy=pickle.load(f)
        assert legacy['fps']==fps and np.array_equal(legacy['root_pos'],q[:,:3])
        assert np.array_equal(legacy['root_rot'],q[:,[4,5,6,3]])
        assert np.array_equal(legacy['dof_pos'],q[:,7:])
        violation=np.maximum(np.maximum(limits[:,0]-q[:,7:],q[:,7:]-limits[:,1])[:,limited],0).max()
        assert np.isclose(violation,report['metrics']['max_joint_limit_violation_rad'],atol=1e-12)
        max_limit=max(max_limit,float(violation))
        for i in range(len(q)):
            data.qpos[:]=q[i]; mujoco.mj_forward(model,data)
            max_fk=max(max_fk,float(np.max(np.abs(data.xpos-stored_fk[i]))))
        velocity=np.abs(np.diff(q[:,7:],axis=0)/np.diff(t)[:,None])
        k,j=np.unravel_index(velocity.argmax(),velocity.shape)
        review_queue.append({'motion_id':row['motion_id'],'output_dir':row['output_dir'],
            'timing_status':row['timing_status'],'peak_joint':joints[j],
            'max_joint_velocity_rad_s':float(velocity[k,j]),
            'source_frame_pair':[int(indices[k]),int(indices[k+1])],
            'position_residual_mean_m':report['metrics']['position_residual_mean_m'],
            'quality_status':'pending_review'})
        unique[digest]={'output_hashes':signature,'frames':len(q)}
        all_frames+=len(q)
    assert max_fk<1e-9
    result={'status':'passed_export_integrity_and_kinematic_consistency',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),'audit_code_sha256':sha(__file__),
        'classified_exports':len(rows),'unique_motions':len(unique),'unique_output_frames':all_frames,
        'previews':previews,'categories':dict(Counter(r['category'] for r in rows)),
        'unique_timing_conflicts':sum(r['timing_status']=='unverified_fps_conflict' for r in review_queue),
        'classified_timing_status_counts':dict(Counter(r['timing_status'] for r in rows)),
        'max_joint_limit_violation_rad':max_limit,'max_fk_reproduction_difference_m':max_fk,
        'classified_payload_bytes_excluding_previews':bytes_total,
        'checks':['All current source, code and model hashes match the frozen batch',
            'All classified payload hashes and cross-category copies match',
            'NPZ/PKL/trace agree on poses, quaternions, joint order and source timing',
            'All saved robot FK frames reproduce with the declared robot model'],
        'quality_status':'pending_review','label_status':'unreviewed',
        'limitations':['Metadata agreement is not independent validation of real FPS',
            'Sampled joint limits do not establish continuous-time feasibility',
            'No contact, collision, dynamics, training or hardware approval']}
    (a.batch/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (a.batch/'review_queue.json').write_text(json.dumps(sorted(review_queue,
        key=lambda r:r['max_joint_velocity_rad_s'],reverse=True),indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
