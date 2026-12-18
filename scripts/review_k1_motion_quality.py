"""Explain actual K1 references: target fidelity, rates and force residual peaks.

Reporting bands localize problems; they are not calibrated training criteria.
Does not modify source motions, model limits, or admission flags.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from motion_pipeline.force_fit_residual import ForceFitResidual
from motion_pipeline.trajectory_rates import generalized_rates


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fidelity(model, q, trace, mapping):
    data = mujoco.MjData(model)
    human_names = trace['human_joint_names'].tolist()
    target_names = trace['scaled_target_names'].tolist()
    targets = trace['scaled_target_positions_m']
    targets_rot = {body: Rotation.from_quat(
        trace['human_quaternions_wxyz'][:, human_names.index(entry[0])], scalar_first=True)
        * Rotation.from_quat(entry[4], scalar_first=True)
        for body, entry in mapping['ik_match_table2'].items()}
    position = []; orientation = []
    for k, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        for body, entry in mapping['ik_match_table2'].items():
            b = model.body(body).id
            position.append(np.linalg.norm(data.xpos[b] - targets[k, target_names.index(entry[0])]))
            orientation.append((targets_rot[body][k].inv() * Rotation.from_quat(
                data.xquat[b], scalar_first=True)).magnitude())
    return dict(mean_m=float(np.mean(position)), p95_m=float(np.percentile(position, 95)),
        mean_orientation_deg=float(np.rad2deg(np.mean(orientation))),
        note='Mapped body origins and rotations; includes zero-position-weight upstream tasks, not marker fitting accuracy')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--dynamics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.output / 'producer.py')
    xml = ROOT / 'third_party/GMR/assets/booster_k1/K1_serial.xml'
    model = mujoco.MjModel.from_xml_path(str(xml))
    dynamics_provenance = json.loads((args.dynamics / 'report.json').read_text('utf-8'))
    assert dynamics_provenance['model_sha256'] == sha(xml)
    names = [model.joint(j).name for j in range(1, model.njnt)]
    results = []
    for number, item in enumerate(json.loads(args.index.read_text('utf-8'))['references']):
        folder = ROOT / item['output_dir']; ref = ROOT / item['reference']
        assert sha(ref) == item['sha256']
        actual_dynamics = dynamics_provenance['results'][number]
        assert actual_dynamics['motion_id'] == item['motion_id'] and actual_dynamics['sha256'] == item['sha256'], 'Dynamics CSV belongs to a different reference version'
        with np.load(ref) as z:
            q = np.c_[z['root_pos_w'], z['root_quat_w'], z['joint_pos']].astype(float)
        with np.load(folder / 'trace.npz') as z:
            trace = {key: z[key].copy() for key in z.files}
        mapping = json.loads((folder / 'mapping.json').read_text('utf-8'))
        velocity, acceleration = generalized_rates(q, .02)
        joint_speed = abs(np.diff(q[:, 7:], axis=0) * 50)
        joint_acc = abs(acceleration[:, 6:])
        vi, vj = np.unravel_index(joint_speed.argmax(), joint_speed.shape)
        ai, aj = np.unravel_index(joint_acc.argmax(), joint_acc.shape)
        dyn = args.dynamics / (item['motion_id'].replace(':', '_') + f'_{number}_frames.csv')
        values = np.loadtxt(dyn, delimiter=',', skiprows=1)
        assert len(values) == len(q)
        diagnostics = []
        fm = mujoco.MjModel.from_xml_path(str(xml))
        fitter = ForceFitResidual(fm, None, .02, [], weight=1., margin=.015)
        labels = ['root_force_' + c for c in 'xyz'] + ['root_moment_' + c for c in 'xyz'] + names
        # Include force-norm peaks as well as peak normalized components.
        indices = set(np.argsort(values[:, 1])[-8:]) | set(np.argsort(values[:, 2])[-4:])
        for k in sorted(indices):
            lo = min(max(k - 1, 0), len(q) - 3)
            poses = q[lo:lo + 3]
            residual, points, forces = fitter.project(poses, k - lo)
            after_contacts = fitter.required(poses, k - lo, points, forces)
            motor_ratio = after_contacts[6:] - residual[6:]
            axis = int(np.argmax(abs(residual)))
            diagnostics.append(dict(frame=int(k), time_s=k / 50, worst_component=labels[axis],
                normalized_residual=residual.tolist(),
                root_force_residual_over_bw=float(np.linalg.norm(residual[:3])),
                fitted_motor_ratio=motor_ratio.tolist(),
                near_limit_motor_names=[names[j] for j in np.flatnonzero(abs(motor_ratio) > .99)],
                normal_contact_force_over_bw=float(forces[:, 2].sum() / fitter.bw) if len(forces) else 0.,
                candidate_contact_bodies=[fm.body(b).name for b, _, _ in points]))
        bands = []
        for band in [.25, .5, 1., 2.]:
            mask = values[:, 1] > band
            edges = np.diff(np.r_[False, mask, False].astype(int))
            starts = np.flatnonzero(edges == 1); ends = np.flatnonzero(edges == -1)
            bands.append(dict(reporting_band=band, frames=int(mask.sum()),
                sample_duration_s=float(mask.sum() / 50),
                runs_s=[[int(s) / 50, (int(e) - 1) / 50] for s, e in zip(starts, ends)]))
        results.append(dict(motion_id=item['motion_id'], sha256=item['sha256'], frames=len(q),
            time_span_s=(len(q) - 1) / 50, fidelity=fidelity(model, q, trace, mapping),
            maximum_joint_interval_speed=dict(value_rad_s=float(joint_speed[vi, vj]), joint=names[vj], time_s=vi / 50),
            maximum_joint_acceleration=dict(value_rad_s2=float(joint_acc[ai, aj]), joint=names[aj], time_s=ai / 50),
            root_translation_acceleration_norm_max_m_s2=float(np.linalg.norm(acceleration[:, :3], axis=1).max()),
            root_body_angular_acceleration_norm_max_rad_s2=float(np.linalg.norm(acceleration[:, 3:6], axis=1).max()),
            reporting_bands_not_admission_thresholds=bands, worst_force_frames=diagnostics))
    report = dict(model_sha256=sha(xml), index_sha256=sha(args.index), results=results,
        normalization=dict(root_force='K1 total mass times gravity',
            root_moment='K1 body weight times 0.5 metres (objective scale, not capacity)',
            joint='Respective original XML motor force limit; no torque limits increased'),
        limitations=['Offline nominal force projection, not measured motor loads or closed-loop tracking',
                     'Positive candidate contacts do not establish source support labels',
                     'No universal pass/fail threshold is inferred from reporting bands'])
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps([dict(motion_id=r['motion_id'], fidelity=r['fidelity'],
        speed=r['maximum_joint_interval_speed'], acceleration=r['maximum_joint_acceleration']) for r in results], indent=2))


if __name__ == '__main__':
    main()
