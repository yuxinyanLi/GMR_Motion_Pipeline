"""Read-only audit of actual K1 float32 references, including 200Hz interpolation.

Writes a new diagnostic directory; never modifies any motion or robot model.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from motion_pipeline.plane_geometry import PlaneGeometry


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def name(m, g):
    return dict(geom_id=int(g), geom_name=m.geom(g).name or '(unnamed)',
                body=m.body(int(m.geom_bodyid[g])).name)


def audit(item, dest):
    ref = ROOT / item['reference']
    folder = ROOT / item['output_dir']
    expected = item['sha256']
    assert sha(ref) == expected
    verified = 0
    for rel, digest in json.loads((folder / 'integrity.json').read_text('utf-8')).items():
        assert sha(folder / rel) == digest, rel
        verified += 1
    provenance = json.loads((folder / 'report.json').read_text('utf-8'))
    source_code_drift = {}
    for rel, digest in provenance['input_hashes'].items():
        if sha(ROOT / rel) == digest:
            continue
        snapshots = [folder / Path(rel).name]
        if rel.startswith('scripts/'):
            snapshots.append(folder / 'producer.py')
        snapshot = next((p for p in snapshots if p.is_file() and sha(p) == digest), None)
        assert Path(rel).suffix == '.py' and snapshot is not None, rel
        source_code_drift[rel] = dict(recorded=digest, current=sha(ROOT / rel),
                                     verified_snapshot=snapshot.relative_to(ROOT).as_posix())
    xml = ROOT / 'third_party/GMR/assets/booster_k1/K1_serial.xml'
    m = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(m)
    geometry = PlaneGeometry(m)
    physical = [g for g in geometry.geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
    visual = [g for g in geometry.geoms if not (m.geom_contype[g] or m.geom_conaffinity[g])]
    with np.load(ref, allow_pickle=False) as z:
        n = len(z['joint_pos'])
        names = z['joint_names'].tolist()
        assert names == [m.joint(i).name for i in range(1, m.njnt)]
        shapes = dict(joint_pos=(n, 22), joint_vel=(n, 22), root_pos_w=(n, 3),
            root_quat_w=(n, 4), root_lin_vel_w=(n, 3), root_ang_vel_w=(n, 3))
        assert float(z['fps'][0]) == 50 and n == item['frames']
        for key, shape in shapes.items():
            assert z[key].shape == shape and np.isfinite(z[key]).all(), key
        q = np.c_[z['root_pos_w'], z['root_quat_w'], z['joint_pos']].astype(float)
        norm_error = float(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1).max())
        assert norm_error < 1e-6
    with np.load(folder / 'robot_motion.npz', allow_pickle=False) as z:
        assert np.array_equal(q.astype(np.float32), z['qpos_wxyz'].astype(np.float32))
        times = z['timestamps_s'].copy()
        assert np.allclose(times, np.arange(n) / 50) and np.allclose(z['source_frame_indices'], times * 120)
    violation = float(max(0, np.maximum(m.jnt_range[1:, 0] - q[:, 7:],
                                       q[:, 7:] - m.jnt_range[1:, 1]).max()))
    delta = np.abs(np.diff(q[:, 7:], axis=0))
    i, j = np.unravel_index(delta.argmax(), delta.shape)
    peak = dict(joint=names[j], frames=[int(i), int(i + 1)],
        times_s=[float(times[i]), float(times[i + 1])],
        step_deg=float(np.rad2deg(delta[i, j])),
        interval_velocity_rad_s=float(delta[i, j] * 50))

    def contact_pairs():
        return {(min(int(c.geom1), int(c.geom2)), max(int(c.geom1), int(c.geom2))): float(c.dist)
            for c in data.contact if m.geom_bodyid[c.geom1] and m.geom_bodyid[c.geom2] and c.dist < -1e-5}

    data.qpos[:] = m.qpos0
    mujoco.mj_forward(m, data)
    default_pairs = contact_pairs()
    rows = []
    # Stated diagnostic interpolation; does not assert the unknown K1 loader uses it.
    dense_times = np.arange((n - 1) * 4 + 1) / 200
    dense = np.zeros((len(dense_times), m.nq))
    dense[:, :3] = np.stack([np.interp(dense_times, times, q[:, k]) for k in range(3)], axis=1)
    dense[:, 3:7] = Slerp(times, Rotation.from_quat(q[:, 3:7], scalar_first=True))(dense_times).as_quat(scalar_first=True)
    dense[:, 7:] = np.stack([np.interp(dense_times, times, q[:, k]) for k in range(7, m.nq)], axis=1)
    worst_ground = None
    worst_self = None
    motion_pairs = set()
    for k, (t, pose) in enumerate(zip(dense_times, dense)):
        data.qpos[:] = pose
        mujoco.mj_forward(m, data)
        zp, gp = min((geometry.lowest(data, g)[0], g) for g in physical)
        zv, gv = min((geometry.lowest(data, g)[0], g) for g in visual)
        pairs = contact_pairs()
        motion_pairs.update(pairs)
        if pairs:
            pair, depth = min(pairs.items(), key=lambda p: p[1])
            if worst_self is None or depth < worst_self['distance_m']:
                worst_self = dict(time_s=float(t), distance_m=depth,
                    geoms=[name(m, g) for g in pair], pair_present_at_default_pose=pair in default_pairs)
        if worst_ground is None or zp < worst_ground['surface_z_m']:
            worst_ground = dict(time_s=float(t), surface_z_m=zp, **name(m, gp))
        rows.append((float(t), zp, zv, len(pairs), int(k % 4 == 0)))
        if k % 1500 == 0:
            print(f"{item['motion_id']} geometry {k}/{len(dense)}", flush=True)
    rows = np.array(rows)
    local = dest / item['motion_id'].replace(':', '_')
    local.mkdir()
    np.savetxt(local / 'frames_200hz.csv', rows, delimiter=',',
        header='time_s,physical_surface_z_m,visual_surface_z_m,negative_internal_contact_pairs,saved_frame', comments='')

    def stats(mask):
        part = rows[mask]
        return dict(samples=len(part), minimum_physical_surface_z_m=float(part[:, 1].min()),
            minimum_visual_surface_z_m=float(part[:, 2].min()),
            physical_penetration_over_1mm_samples=int(np.sum(part[:, 1] < -.001)),
            physical_penetration_over_10mm_samples=int(np.sum(part[:, 1] < -.01)),
            internal_negative_contact_samples=int(np.sum(part[:, 3] > 0)))

    result = dict(motion_id=item['motion_id'], reference=item['reference'], sha256=expected,
        input_hashes_verified=True, verified_output_files=verified, frames=n, fps=50,
        source_code_drift=source_code_drift,
        joint_count=22, format_valid=True, finite=True, max_quaternion_norm_error=norm_error,
        max_joint_limit_violation_rad=violation, joint_range_pass=violation < 1e-6,
        complete_time_grid_pass=True, largest_joint_step=peak,
        saved_50hz=stats(rows[:, 4] == 1), interpolated_200hz=stats(np.ones(len(rows), dtype=bool)),
        deepest_physical_ground=worst_ground, deepest_internal_contact=worst_self,
        default_pose_negative_internal_pairs=[dict(geoms=[name(m, g) for g in pair], distance_m=dist)
            for pair, dist in default_pairs.items()],
        negative_contact_pair_count=len(motion_pairs),
        pairs_also_present_at_default_count=len(motion_pairs.intersection(default_pairs)),
        admission='not_eligible_for_training_trial',
        verified_blocker=('Centimetre-scale physical ground penetration' if rows[:,1].min()<-.01
                          else 'Residual physical ground penetration' if rows[:,1].min()<-.001
                          else 'Internal contact requires review' if np.any(rows[:,3]>0)
                          else 'Sampled geometry bands passed; continuity/dynamics/admission require separate review'),
        pending=['Review large joint changes against human targets and IK iteration history',
                 'Review model internal contact pairs against actual geometry',
                 'Contact/dynamics/actuator capability, K1 loader compatibility and closed-loop tracking unverified'],
        thresholds={'joint_range_tolerance_rad':1e-6, 'contact_diagnostic_tolerance_m':1e-5,
            'ground_reporting_bands_m':[.001, .01],
            'note':'Reporting bands, not universal training pass laws; consult measured geometry and separate dynamics/admission review'},
        interpolation='Root SLERP; linear translation and hinge coordinates, 200Hz; diagnostic assumption, not verified K1 loader behavior',
        model_sha256=sha(xml), code_sha256=sha(Path(__file__)))
    assert sha(ref) == expected
    (local / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--index', type=Path, default=ROOT / 'data/indexes/retargeting/run_20261217_k1_pair_baseline_v1/manifest.json')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    index = json.loads(args.index.read_text('utf-8'))
    results = [audit(item, args.output) for item in index['references']]
    (args.output / 'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
