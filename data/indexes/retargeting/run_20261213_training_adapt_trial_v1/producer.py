"""Verify versioned delivery bundles and index only explicitly admitted trial files."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
BUNDLES = [
    ('90_19', '01_run_up_backflip', 'trial', 433),
    ('85_14', '06_multiple_backflips', 'review', 1237),
]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def relative(path):
    return path.relative_to(ROOT).as_posix()


def main():
    clips, verification = [], []
    for clip, category, kind, count in BUNDLES:
        bundle = ROOT / f'projects/{category}/outputs/unitree_g1/cmu_{clip}/run_20261213_training_adapt_{kind}_v2'
        integrity = read(bundle / 'integrity.json')
        actual_files = {p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file()}
        assert actual_files == set(integrity) | {'integrity.json'}
        assert all(sha(bundle / name) == digest for name, digest in integrity.items())
        report, admission = read(bundle / 'report.json'), read(bundle / 'admission.json')
        review = read(bundle / 'trial_review.json')
        assert report['config']['no_custom_extensions'] is False
        assert report['config']['algorithm'] == 'independent_training_adaptation_extension'
        ready = admission['decision'] == 'data_ready_for_controlled_training_trial'
        assert report['training_eligible'] is ready
        assert report['data_ready_for_training_trial'] is ready
        assert sha(bundle / 'trial_review.json') == admission['review_sha256']
        assert review['format_and_kinematic_checks_passed'] and all(review['checks'].values())
        training = bundle / f'supermimic_reference/cmu{clip}_G1_50fps.npz'
        assert sha(training) == admission['training_reference_sha256']
        conversion = read(training.parent / 'conversion.json')
        assert conversion['training_eligible'] is ready
        assert conversion['same_grid_pose_identity_copy'] is True
        with np.load(training, allow_pickle=False) as z, np.load(bundle / 'trace.npz', allow_pickle=False) as trace:
            q = trace['qpos_wxyz']
            assert q.shape == (count, 36) and np.isfinite(q).all()
            assert z['joint_pos'].shape == (count, 29) and z['fps'].size == 1 and z['fps'].item() == 50
            assert np.array_equal(z['joint_pos'], q[:, 7:].astype(np.float32))
            assert np.array_equal(z['root_pos_w'], q[:, :3].astype(np.float32))
            assert np.array_equal(z['root_quat_w'], q[:, 3:7].astype(np.float32))
            for key in ['joint_vel', 'root_lin_vel_w', 'root_ang_vel_w']:
                assert len(z[key]) == count and np.isfinite(z[key]).all()
        dynamics = read(bundle / 'training_file_dynamics_screen.json')
        assert dynamics['solved_frames'] == count and not dynamics['unsolved_frames']
        row = {
            'motion_id': f'cmu:{clip}', 'variant': bundle.name,
            'stage': admission['decision'], 'output_dir': relative(bundle),
            'robot_motion_npz': relative(bundle / 'robot_motion.npz'),
            'training_format_npz': relative(training),
            'training_format_sha256': sha(training),
            'admission_path': relative(bundle / 'admission.json'),
            'admission_sha256': sha(bundle / 'admission.json'),
            'bundle_integrity_sha256': sha(bundle / 'integrity.json'),
            'frames': count, 'fps': 50, 'timestamp_span_s': (count - 1) / 50,
            'data_ready_for_training_trial': ready,
            'controlled_tracking_validated': False, 'policy_training_completed': False,
            'real_robot_validated': False, 'semantic_label_reviewed': False,
        }
        clips.append(row)
        verification.append({'motion_id': row['motion_id'], 'verified_bundle_files': len(integrity),
                             'training_poses_equal_float32_optimized_poses': True,
                             'all_frames_dynamics_diagnostic_solved': True})
    approved = [row for row in clips if row['data_ready_for_training_trial']]
    assert [row['motion_id'] for row in approved] == ['cmu:90_19']
    write(OUT / 'manifest.json', {
        'status': 'reviewed_reference_data_for_controlled_trial', 'clips': clips,
        'data_ready_for_training_trial_count': len(approved),
        'quality_note': 'docs/质量排查/run_20261212_projects_v1/整段训练适配与验收_20261213.md',
        'scope': 'Conditional engineering admission for an initial controlled trial; not validated policy tracking or hardware execution',
        'notes': ['CSV is an index; full motion and reference NPZ files are in projects.',
                  'Only cmu:90_19 belongs to the admitted trial list; cmu:85_14 remains a research candidate.',
                  'Paper baselines, original data, models and historical outputs are preserved.'],
    })
    write(OUT / 'training_manifest.json', {
        'robot': 'unitree_g1', 'scope': 'controlled_trial_reference_only',
        'training_started': False, 'references': approved,
        'excluded_motion_ids': ['cmu:85_14'],
        'admission_is_not_dynamic_tracking_validation': True,
    })
    with (OUT / 'motions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(clips[0]))
        writer.writeheader()
        writer.writerows(clips)
    write(OUT / 'verification.json', {'status': 'passed', 'bundles': verification,
                                    'producer_sha256': sha(Path(__file__)),
                                    'manifest_sha256': sha(OUT / 'manifest.json'),
                                    'training_manifest_sha256': sha(OUT / 'training_manifest.json')})
    print(json.dumps({'status': 'verified', 'indexed_clips': len(clips),
                      'trial_admitted_clips': len(approved)}, indent=2))


if __name__ == '__main__':
    main()
