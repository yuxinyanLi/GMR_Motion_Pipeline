"""Compare saved paper trials against the pinned training model, without edits.

This is reference-data screening. It neither runs training nor certifies policy
tracking. Numerical review triggers must not be presented as paper benchmarks.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np
from motion_pipeline.plane_geometry import PlaneGeometry


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    xml = ROOT / 'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/training_g1_diagnostic.xml'
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    plane = PlaneGeometry(model)
    names = [model.joint(j).name for j in range(1, model.njnt)]
    limits = model.jnt_range[1:]
    tendon_ids = np.flatnonzero(model.tendon_limited)
    records = []
    for path in sorted((ROOT / 'evaluation/diagnostics').glob('cmu*_paper_tuning_*/report.json')):
        quality = json.loads(path.read_text(encoding='utf-8'))
        run = ROOT / quality['run']
        report = json.loads((run / 'report.json').read_text(encoding='utf-8'))
        with np.load(run / 'trace.npz', allow_pickle=False) as z:
            q = z['qpos_wxyz']
            assert z['robot_joint_names'].tolist() == names
            times = z['timestamps_s']
        integrity = json.loads((run / 'integrity.json').read_text())
        assert all(sha(run / f) == h for f, h in integrity.items())
        assert sha(Path(report['source_path'])) == report['source']['sha256']
        assert sha(run / 'robot_motion.npz') == quality['motion_sha256']
        assert np.isfinite(q).all()
        assert np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)) < 1e-6
        with np.load(run / 'raw_before_height.npz') as z:
            raw = z['qpos_wxyz']
            initial = z['initial_qpos_wxyz']
            assert np.array_equal(initial[1:], raw[:-1])
            shift = q - raw
            assert np.allclose(np.delete(shift, 2, axis=1), 0)
            assert np.allclose(shift[:, 2], shift[0, 2])
        violation = np.maximum(np.maximum(limits[:, 0] - q[:, 7:], q[:, 7:] - limits[:, 1]), 0)
        tendon_max = 0.
        tendon_frames = 0
        min_floor = np.inf
        pairs = {}
        min_origin = np.inf
        for frame, pose in enumerate(q):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            min_origin = min(min_origin, float(data.xpos[1:, 2].min()))
            min_floor = min(min_floor, min(plane.lowest(data, g)[0] for g in plane.geoms))
            if len(tendon_ids):
                length = data.ten_length[tendon_ids]
                bounds = model.tendon_range[tendon_ids]
                excess = float(np.maximum(np.maximum(bounds[:, 0] - length, length - bounds[:, 1]), 0).max())
                tendon_max = max(tendon_max, excess)
                tendon_frames += excess > 1e-6
            for contact in data.contact:
                b1, b2 = model.geom_bodyid[np.array(contact.geom, dtype=int)]
                if 0 in (b1, b2) or contact.dist >= -.001:
                    continue
                key = '|'.join(sorted([model.body(int(b1)).name, model.body(int(b2)).name]))
                pair = pairs.setdefault(key, {'frames': set(), 'min_distance_m': 0.})
                pair['frames'].add(frame)
                pair['min_distance_m'] = min(pair['min_distance_m'], float(contact.dist))
        pair_summary = {k: {'frames': len(v['frames']), 'first_time_s': float(times[min(v['frames'])]),
                            'min_distance_m': v['min_distance_m']} for k, v in pairs.items()}
        blockers = []
        if min_floor < -.001:
            blockers.append('training-model surface below plane by more than 1mm')
        if violation.max() > 1e-6:
            blockers.append('training-model individual joint limits exceeded')
        if tendon_frames:
            blockers.append('training-model coupled ankle tendon limits exceeded')
        if pairs:
            blockers.append('configured collision proxies require pair-specific review')
        if quality['max_joint_step_deg'] > 30:
            blockers.append('single-frame hinge change above 30deg review trigger')
        record = dict(quality)
        record.update(training_eligible=False, input_sha256=report['source']['sha256'], human_input_variant=report.get('human_input_variant'),
                      integrity_verified=True, warm_start_verified=True, constant_height_verified=True,
                      training_model_sha256=sha(xml), training_joint_limit_frames=int((violation > 1e-6).any(axis=1).sum()),
                      training_joint_limit_max_rad=float(violation.max()), training_tendon_limit_frames=tendon_frames,
                      training_tendon_limit_max=tendon_max, training_min_surface_height_m=min_floor,
                      training_min_body_origin_height_m=min_origin, training_collision_pairs=pair_summary,
                      screening_blockers=blockers, policy_tracking='not_run', status='not_admitted_to_training')
        records.append(record)
    result = {'status': 'reference_screening_not_training_or_policy_tracking', 'training_eligible': False,
              'code_sha256': sha(__file__), 'training_model': str(xml.relative_to(ROOT)),
              'training_model_sha256': sha(xml), 'trials': records,
              'criteria_note': '1mm geometry, 1e-6rad limits and 30deg step are project review triggers, not published universal trainability thresholds.',
              'limitations': ['Collision distances use configured convex proxies; assembly pairs need review.',
                              'Saved reference frames at each recorded FPS; not a final 50Hz/200Hz acceptance.',
                              'No complete training environment, trained policy rollouts or real-robot validation.',
                              'A parameter search without a passing candidate does not prove no paper-method solution exists.']}
    (args.output / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    columns = ['run', 'frames', 'fps', 'max_joint_step_deg', 'max_joint_speed_rad_s', 'configured_self_collision_frames',
               'minimum_mesh_and_physical_height_m', 'training_joint_limit_frames', 'training_joint_limit_max_rad',
               'training_tendon_limit_frames', 'training_tendon_limit_max', 'training_min_surface_height_m', 'training_eligible']
    with (args.output / 'comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({'trials': len(records), 'training_eligible': False, 'report': str(args.output / 'report.json')}))


if __name__ == '__main__':
    main()
