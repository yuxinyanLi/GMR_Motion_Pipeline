"""Merge disjoint, provenance-checked K1 repairs; export the complete clip.

This performs no new optimization and grants no training admission. Every part
must differ from the common seed only inside its declared window, whose first
and last two samples remain fixed. Shared frozen endpoints are restored exactly.
"""
import argparse
import hashlib
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def merge(seed, parts, output, clip):
    seed = seed.resolve()
    output = output.resolve()
    assert output.is_relative_to(ROOT) and not output.exists()
    base = load(seed / 'robot_motion.npz')
    q = base['qpos_wxyz'].copy()
    original = q.copy()
    used = np.zeros(len(q), dtype=bool)
    provenance = []
    inputs = [seed / 'robot_motion.npz', seed / 'trace.npz', seed / 'mapping.json',
              ROOT / 'third_party/GMR/assets/booster_k1/K1_serial.xml', Path(__file__)]
    for folder in parts:
        folder = folder.resolve()
        report = json.loads((folder / 'report.json').read_text('utf-8'))
        for rel, digest in json.loads((folder / 'integrity.json').read_text('utf-8')).items():
            assert sha(folder / rel) == digest, (folder, rel)
        assert report['window_boundaries_fixed']
        start, end = report['modification_window_frames']
        assert 0 <= start < end < len(q) and end - start >= 4
        part = load(folder / 'robot_motion.npz')
        for key in ['timestamps_s', 'source_frame_indices', 'joint_names', 'fps']:
            assert np.array_equal(base[key], part[key]), (folder, key)
        pose = part['qpos_wxyz']
        assert pose.shape == q.shape and np.isfinite(pose).all()
        assert (folder / 'mapping.json').read_bytes() == (seed / 'mapping.json').read_bytes()
        interior = np.zeros(len(q), dtype=bool)
        interior[start + 2:end - 1] = True
        # SO(3) round trips may change fixed quaternion components at roundoff.
        outside_error = float(np.abs(pose[~interior] - original[~interior]).max())
        assert outside_error < 2e-14, (folder, outside_error)
        assert not np.any(used & interior), 'Overlapping variable windows'
        q[interior] = pose[interior]
        used |= interior
        provenance.append(dict(output_dir=folder.relative_to(ROOT).as_posix(),
            window_frames_inclusive=[start, end], variable_frames_inclusive=[start + 2, end - 2],
            outside_variable_window_max_abs_difference=outside_error,
            sha256=sha(folder / 'robot_motion.npz')))
        inputs += [folder / 'robot_motion.npz', folder / 'report.json', folder / 'integrity.json']
    assert np.array_equal(q[~used], original[~used])
    output.mkdir(parents=True)
    trace = load(seed / 'trace.npz')
    trace['qpos_wxyz'] = q
    np.savez_compressed(output / 'trace.npz', **trace)
    base['qpos_wxyz'] = q
    np.savez_compressed(output / 'robot_motion.npz', **base)
    rotations = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    angular = (rotations[1:] * rotations[:-1].inv()).as_rotvec() * 50
    angular = np.vstack([angular[0], (angular[:-1] + angular[1:]) / 2, angular[-1]])
    refdir = output / 'reference'
    refdir.mkdir()
    ref = refdir / f'cmu{clip}_K1_50fps.npz'
    np.savez_compressed(ref, fps=np.array([50.]), joint_names=base['joint_names'],
        joint_pos=q[:, 7:].astype(np.float32), joint_vel=np.gradient(q[:, 7:], .02, axis=0).astype(np.float32),
        root_pos_w=q[:, :3].astype(np.float32), root_quat_w=q[:, 3:7].astype(np.float32),
        root_lin_vel_w=np.gradient(q[:, :3], .02, axis=0).astype(np.float32), root_ang_vel_w=angular.astype(np.float32))
    with (output / 'robot_motion.pkl').open('wb') as stream:
        pickle.dump(dict(fps=50., root_pos=q[:, :3], root_rot=q[:, [4, 5, 6, 3]], dof_pos=q[:, 7:]), stream)
    shutil.copyfile(seed / 'mapping.json', output / 'mapping.json')
    shutil.copyfile(__file__, output / 'producer.py')
    write(output / 'report.json', dict(motion_id='cmu:' + clip, robot='booster_k1',
        method='Complete common-seed trajectory with disjoint constrained-optimization window repairs',
        seed=seed.relative_to(ROOT).as_posix(), parts=provenance, frames=len(q), fps=50,
        unchanged_outside_variable_windows=True, training_eligible=False,
        coordinates='Z-up, metres, root quaternion wxyz; joint radians; world root velocities',
        input_hashes={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        limitations=['No training admission is granted by merging',
                    'Full float32 geometry, force fit, fidelity and boundary review still required']))
    write(output / 'integrity.json', {p.relative_to(output).as_posix(): sha(p)
                                      for p in output.rglob('*') if p.is_file()})
    return dict(motion_id='cmu:' + clip, output_dir=output.relative_to(ROOT).as_posix(),
                reference=ref.relative_to(ROOT).as_posix(), sha256=sha(ref), frames=len(q), training_eligible=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--clip', choices=['90_19', '85_14'])
    args = parser.parse_args()
    assert not args.index.exists()
    plan = json.loads(args.plan.read_text('utf-8'))
    selected = [item for item in plan['motions'] if args.clip is None or item['clip'] == args.clip]
    assert selected
    items = [merge(ROOT / item['seed'], [ROOT / p for p in item['parts']],
                   ROOT / item['output'], item['clip']) for item in selected]
    args.index.parent.mkdir(parents=True, exist_ok=True)
    write(args.index, dict(robot='booster_k1', plan_sha256=sha(args.plan), references=items))
    print(json.dumps(items, indent=2))


if __name__ == '__main__':
    main()
