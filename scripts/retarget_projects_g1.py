"""Retarget complete project candidates; classify actual exports, preserve provenance.

Run once, or resume the same immutable inputs with --batch-id ID --resume.
No semantic approval, dynamics validation, training, Git commit or push occurs.
"""
import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'scripts'))
from run_g1_baseline import run, sha, write_csv
import csv
import numpy as np


def relative(path):
    return Path(path).resolve().relative_to(PROJECT).as_posix()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def collect():
    assignments, groups = [], {}
    for catalog in sorted((PROJECT/'projects').glob('[0-9][0-9]_*/candidates.csv')):
        seen = set()
        with catalog.open(encoding='utf-8-sig', newline='') as f:
            for source in csv.DictReader(f):
                motion = (catalog.parent/source['local_path']).resolve()
                motion.relative_to((catalog.parent/'motions').resolve())
                if sha(motion) != source['sha256']:
                    raise ValueError(f'Project source hash mismatch: {motion}')
                key = source['motion_id'].replace(':', '_')
                if not re.fullmatch(r'[A-Za-z0-9_]+', key) or key in seen:
                    raise ValueError(f'Unsafe or duplicate motion id in {catalog}: {key}')
                seen.add(key)
                with np.load(motion, allow_pickle=False) as z:
                    if len(z['trans']) != int(source['frames']) or float(z['mocap_frame_rate']) != float(source['fps']):
                        raise ValueError(f'Source frames/FPS mismatch: {motion}')
                    gender = str(z['gender'].item())
                item = {'category':catalog.parent.name, 'key':key, 'source':source,
                        'project_source':relative(motion), 'gender':gender,
                        'candidate_catalog':relative(catalog), 'catalog_sha256':sha(catalog)}
                assignments.append(item)
                group = groups.setdefault(source['sha256'], [])
                if group and any(source[k] != group[0]['source'][k]
                                 for k in ('motion_id', 'frames', 'fps', 'original_cmu_fps')):
                    raise ValueError('Identical bytes have inconsistent source identity/timing')
                group.append(item)
    if not assignments:
        raise ValueError('No numbered project candidates found')
    return assignments, groups


def verify_payload(folder):
    manifest = json.loads((folder/'integrity.json').read_text(encoding='utf-8'))
    for name, digest in manifest.items():
        if sha(folder/name) != digest:
            raise ValueError(f'Export changed since creation: {folder/name}')
    for name in ('robot_motion.npz', 'robot_motion.pkl', 'trace.npz', 'report.json', 'category.json'):
        if name not in manifest:
            raise ValueError(f'Incomplete export manifest: {name}')


def seal(folder):
    save_json(folder/'integrity.json', {p.name:sha(p) for p in sorted(folder.iterdir())
                                      if p.is_file() and p.name != 'integrity.json'})


def portable_export(folder, report):
    with np.load(folder/'trace.npz', allow_pickle=False) as z:
        q = z['qpos_wxyz']; t = z['timestamps_s']; indices = z['source_frame_indices']
        joint_names = z['robot_joint_names']
        if q.shape != (len(t),36) or not np.isfinite(q).all():
            raise ValueError('Invalid exported qpos')
        if len(t)<2 or not np.allclose(np.diff(t), 1/report['time']['target_fps'], atol=1e-9):
            raise ValueError('Invalid output timestamps')
        if not np.allclose(t, indices/report['time']['source_fps'], atol=1e-9):
            raise ValueError('Source timestamps lost during export')
        if np.max(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1)) > 1e-6 or len(joint_names)!=29:
            raise ValueError('Invalid root quaternions or joint order')
        np.savez_compressed(folder/'robot_motion.npz', fps=np.array(report['time']['target_fps']),
            timestamps_s=t, source_frame_indices=indices, qpos_wxyz=q,
            root_pos=q[:,:3], root_quat_wxyz=q[:,3:7], root_quat_xyzw=q[:,[4,5,6,3]],
            dof_pos=q[:,7:], joint_names=joint_names)
    # Check the stored portable archive, not only arrays in memory.
    with np.load(folder/'robot_motion.npz', allow_pickle=False) as z:
        if not np.array_equal(z['qpos_wxyz'], q) or not np.array_equal(z['joint_names'], joint_names):
            raise ValueError('Portable export round trip failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT/'configs/experiments/0003_projects_g1.json')
    parser.add_argument('--batch-id', default='run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--limit', type=int, help='Process at most this many unique clips; later resume without a limit')
    args = parser.parse_args()
    if not re.fullmatch(r'run_[A-Za-z0-9_-]+', args.batch_id):
        raise ValueError('Batch id must be a safe run_ identifier')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if config['robot']!='unitree_g1' or config['timing_conflict_policy']!='use_declared_npz_time_and_flag_unverified':
        raise ValueError('Unsupported robot or timing-conflict policy')
    models = json.loads((PROJECT/'configs/models.local.json').read_text(encoding='utf-8'))
    commit = subprocess.check_output(['git','-C',str(PROJECT/'third_party/GMR'),'rev-parse','HEAD'],text=True).strip()
    if commit != models['upstream']['revision']:
        raise ValueError('Upstream revision mismatch')
    assignments, groups = collect()
    root = PROJECT/'data/indexes/retargeting'/args.batch_id
    if root.exists() and not args.resume:
        raise FileExistsError('Batch already exists; use --resume to verify and continue, or a new batch id')
    if args.resume and not root.exists():
        raise FileNotFoundError('Cannot resume a nonexistent batch')
    code_paths = [Path(__file__), PROJECT/'scripts/run_g1_baseline.py',
                  PROJECT/'motion_pipeline/smplx_adapter.py', args.config.resolve(),
                  PROJECT/'configs/models.local.json', PROJECT/config['ik_config']]
    code_paths += sorted((PROJECT/'third_party/GMR/general_motion_retargeting').rglob('*.py'))
    robot_dir = (PROJECT/models['robots']['unitree_g1']['mjcf']).parent
    asset_paths = sorted(p for p in robot_dir.rglob('*') if p.is_file())
    body_paths = [PROJECT/models['smplx']['model_root']/'smplx'/f'SMPLX_{g.upper()}.{models["smplx"]["extension"]}'
                  for g in sorted({a['gender'] for a in assignments})]
    input_hashes = {relative(p):sha(p) for p in code_paths+asset_paths+body_paths}
    signature = {'config':config, 'gmr_commit':commit, 'input_hashes':input_hashes, 'assignments':assignments}
    if args.resume:
        if json.loads((root/'inputs.json').read_text(encoding='utf-8')) != signature:
            raise ValueError('Inputs/code/models changed: start a new batch instead of mixing versions')
        records = json.loads((root/'index.json').read_text(encoding='utf-8'))
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root/'inputs.json', signature)
        # Small source/config/license snapshots are independent of subsequent workspace edits.
        for path in code_paths + [PROJECT/'third_party/GMR/LICENSE', robot_dir/'LICENSE']:
            dest = root/'input_snapshot'/relative(path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        records = [{'category':a['category'], 'motion_id':a['source']['motion_id'],
                    'source_sha256':a['source']['sha256'], 'project_source':a['project_source'],
                    'label_status':a['source']['review_status'], 'evidence_status':a['source']['evidence_status'],
                    'status':'pending', 'quality_status':'pending_review', 'timing_status':'pending',
                    'attempt':0, 'output_dir':'', 'frames':0, 'output_fps':config['target_fps'],
                    'position_error_mean_m':'', 'max_joint_velocity_rad_s':'',
                    'max_joint_limit_violation_rad':'', 'error':''} for a in assignments]
    by_assignment = {(r['category'],r['motion_id']):r for r in records}

    def checkpoint():
        save_json(root/'index.json', records)
        write_csv(root/'index.csv', records)
        counts = Counter(r['status'] for r in records)
        save_json(root/'summary.json', {'batch_id':args.batch_id, 'robot':'unitree_g1',
            'status':'complete' if not counts.get('pending') else 'in_progress',
            'assignments':len(records), 'unique_source_motions':len(groups), 'counts':dict(counts),
            'unique_exported_motions':len({r['source_sha256'] for r in records if r['status']=='exported'}),
            'categories':{c:dict(Counter(r['status'] for r in records if r['category']==c))
                          for c in sorted({r['category'] for r in records})},
            'timing_status_counts':dict(Counter(r['timing_status'] for r in records)),
            'all_quality_status':'pending_review',
            'updated_at_utc':datetime.now(timezone.utc).isoformat(),
            'limitations':['Candidate assignments are not approved action labels',
                'FPS conflicts use the NPZ declaration provisionally; speed/acceleration remain uncertain',
                'No contact, collision, tracking dynamics, training or hardware validation',
                'No trimming or per-category tuning; integer decimation has no anti-alias filter']})

    checkpoint()
    model_cache, hash_cache = {}, {}
    processed = 0
    for number, items in enumerate(groups.values(), 1):
        rows = [by_assignment[(a['category'],a['source']['motion_id'])] for a in items]
        completed = [r for r in rows if r['status']=='exported']
        for row in completed:
            verify_payload(PROJECT/row['output_dir'])
        if len(completed)==len(rows):
            continue
        if args.limit is not None and processed>=args.limit:
            break
        item = items[0]
        print(f'[{number}/{len(groups)}] {item["source"]["motion_id"]}: {len(items)} category assignment(s)',flush=True)
        try:
            if completed:
                canonical = PROJECT/completed[0]['output_dir']
                report = json.loads((canonical/'report.json').read_text(encoding='utf-8'))
            else:
                first_row = rows[0]
                attempt = first_row['attempt']+1
                base = PROJECT/'projects'/item['category']/'outputs/unitree_g1'/item['key']
                canonical = base/(args.batch_id if attempt==1 else f'{args.batch_id}_attempt_{attempt:02d}')
                while canonical.exists():
                    attempt += 1
                    canonical = base/f'{args.batch_id}_attempt_{attempt:02d}'
                first_row.update(attempt=attempt, output_dir=relative(canonical))
                run_config = dict(config, motion_id=item['source']['motion_id'])
                config_path = root/'configs'/f'{item["key"]}.json'
                if not config_path.exists():
                    save_json(config_path, run_config)
                canonical.parent.mkdir(parents=True, exist_ok=True)
                log_path = root/'logs'/f'{item["key"]}_attempt_{attempt:02d}.txt'
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open('w',encoding='utf-8') as log, redirect_stdout(log), redirect_stderr(log):
                    report = run(config_path, canonical, source_override=item['source'],
                        motion_override=PROJECT/item['project_source'], allow_timing_conflict=True,
                        model_cache=model_cache, progress_every=100, hash_cache=hash_cache)
                portable_export(canonical, report)
            for assignment, row in zip(items, rows):
                if row['status']=='exported':
                    continue
                if row['output_dir'] and PROJECT/row['output_dir']==canonical:
                    dest = canonical
                else:
                    attempt = row['attempt']+1
                    base = PROJECT/'projects'/assignment['category']/'outputs/unitree_g1'/assignment['key']
                    dest = base/(args.batch_id if attempt==1 else f'{args.batch_id}_attempt_{attempt:02d}')
                    while dest.exists():
                        attempt += 1
                        dest = base/f'{args.batch_id}_attempt_{attempt:02d}'
                    row.update(attempt=attempt, output_dir=relative(dest))
                    shutil.copytree(canonical, dest, ignore=shutil.ignore_patterns('category.json','integrity.json'))
                save_json(dest/'category.json', {'batch_id':args.batch_id, 'category':assignment['category'],
                    'source':assignment['source'], 'project_source':assignment['project_source'],
                    'computed_from_project_source':report['source_path'],
                    'same_sha256_shared_computation':len(items)>1,
                    'label_status':'unreviewed', 'quality_status':'pending_review',
                    'timing_status':report['time']['timing_status'],
                    'batch_provenance':relative(root/'inputs.json')})
                seal(dest)
                verify_payload(dest)
                row.update(status='exported', timing_status=report['time']['timing_status'],
                    frames=report['time']['output_frames'], error='',
                    position_error_mean_m=report['metrics']['position_residual_mean_m'],
                    max_joint_velocity_rad_s=report['metrics']['max_joint_velocity_rad_s'],
                    max_joint_limit_violation_rad=report['metrics']['max_joint_limit_violation_rad'])
        except Exception as exc:
            for row in rows:
                if row['status']!='exported':
                    row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            save_json(root/'failures'/f'{item["key"]}.json',
                      {'error':str(exc),'traceback':traceback.format_exc(),'assignments':items})
            print(f'FAILED {item["key"]}: {exc}',flush=True)
        checkpoint()
        processed += 1
        print(f'  {dict(Counter(r["status"] for r in records))}',flush=True)
    checkpoint()
    print(json.dumps({'index':relative(root/'index.csv'),
                      'counts':dict(Counter(r['status'] for r in records))}),flush=True)
    if any(r['status']=='failed' for r in records):
        sys.exit(1)


if __name__=='__main__':
    main()
