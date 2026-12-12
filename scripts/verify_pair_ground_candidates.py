"""Audit only 88_05/90_19 ground revisions against stored data and full mesh FK.

Preserve inherited export metadata before clarifying its historical fields.
No IK, filtering, trajectory changes, visualization, or dynamics are performed.
"""
import csv
import hashlib
import importlib.metadata
import json
import pickle
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from motion_pipeline.ground_plane_limit import GroundPlaneVertexLimit


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def vertices(model, geom):
    mesh = int(model.geom_dataid[geom])
    start = int(model.mesh_vertadr[mesh])
    return model.mesh_vert[start:start + int(model.mesh_vertnum[mesh])].astype(float)


def world_points(data, geom, points):
    return (data.geom_xmat[geom].reshape(3, 3) @ points.T).T + data.geom_xpos[geom]


def main():
    evidence = ROOT / 'evaluation/diagnostics/pair_ground_export_validation_v1'
    evidence.mkdir(exist_ok=False)
    xml = ROOT / 'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    geoms = [int(g) for side in ('left', 'right')
             for g in np.where(model.geom_bodyid == model.body(side + '_ankle_roll_link').id)[0]
             if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    assert len(geoms) == 2
    full_vertices = [vertices(model, g) for g in geoms]
    plane = model.geom('floor').id
    cases = {}
    for mid in ('88_05', '90_19'):
        run = ROOT / f'projects/01_run_up_backflip/outputs/unitree_g1/cmu_{mid}/run_20261212_pair_ground_v2'
        case_dir = evidence / mid
        case_dir.mkdir()
        integrity = json.loads((run / 'integrity.json').read_text())
        assert all(sha(run / f) == h for f, h in integrity.items())
        report = json.loads((run / 'report.json').read_text(encoding='utf-8'))
        assert all(sha(ROOT / f) == h for f, h in report['input_hashes'].items())
        parent = ROOT / report['profile']['parent_output']
        trace = arrays(run / 'trace.npz')
        old = arrays(parent / 'trace.npz')
        portable = arrays(run / 'robot_motion.npz')
        trial = arrays(ROOT / f'evaluation/diagnostics/pair_ground_vertex_v2/{mid}/ground_limit.npz')
        q = trace['qpos_wxyz']
        assert np.array_equal(q, portable['qpos_wxyz']) and np.array_equal(q, trial['qpos_wxyz'])
        # Only our locally generated pickle is loaded; no downloaded pickle metadata.
        with (run / 'robot_motion.pkl').open('rb') as f:
            pkl = pickle.load(f)
        assert pkl['fps'] == portable['fps'] == 60
        for key, expected in [('root_pos', q[:, :3]), ('root_rot', q[:, [4, 5, 6, 3]]), ('dof_pos', q[:, 7:])]:
            assert np.array_equal(pkl[key], expected)
        retained = [k for k in old if k not in ('qpos_wxyz', 'robot_positions_m')]
        assert all(np.array_equal(trace[k], old[k]) for k in retained)
        t = trace['timestamps_s']; indices = trace['source_frame_indices']
        expected_indices = np.arange(0, report['time']['source_frames'], report['time']['stride'])
        assert np.array_equal(indices, expected_indices)
        assert np.allclose(t, indices / report['time']['source_fps'], atol=1e-12, rtol=0)
        assert np.allclose(np.diff(t), 1 / 60, atol=1e-12, rtol=0)
        assert np.isfinite(q).all()
        assert np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)) < 1e-10
        distances = []; fk_error = 0.
        for i, pose in enumerate(q):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            n = data.geom_xmat[plane].reshape(3, 3)[:, 2]
            origin = data.geom_xpos[plane]
            distances.append([float(((world_points(data, g, v) - origin) @ n).min())
                              for g, v in zip(geoms, full_vertices)])
            fk_error = max(fk_error, float(np.max(np.abs(data.xpos - trace['robot_positions_m'][i]))))
        distances = np.asarray(distances)
        assert fk_error < 1e-10
        assert np.max(np.abs(distances - trial['foot_surface_clearance_m'])) < 1e-10
        assert distances.min() > 0
        ids = [j for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
        limited = model.jnt_limited[ids].astype(bool)
        limits = model.jnt_range[ids]
        violation = float(np.maximum(np.maximum(limits[:, 0] - q[:, 7:], q[:, 7:] - limits[:, 1])[:, limited], 0).max())
        assert violation < 1e-8
        step = np.degrees(np.abs(np.diff(q[:, 7:], axis=0)))
        peak_i, peak_j = np.unravel_index(step.argmax(), step.shape)
        # Source and robot rotations use SO(3) differences, not quaternion subtraction.
        joint = 'left_wrist' if mid == '88_05' else 'right_shoulder'
        human_i = trace['human_joint_names'].tolist().index(joint)
        hrot = Rotation.from_quat(trace['human_quaternions_wxyz'][:, human_i], scalar_first=True)
        source_world_step = np.degrees((hrot[peak_i].inv() * hrot[peak_i + 1]).magnitude())
        with (case_dir / 'full_mesh_clearance.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f); writer.writerow(['frame', 'source_frame', 'time_s', 'left_m', 'right_m'])
            writer.writerows(zip(range(len(q)), indices, t, distances[:, 0], distances[:, 1]))
        # Correct ambiguous fields copied by the exporter. Preserve the exact old metadata.
        for name in ('report.json', 'integrity.json'):
            (case_dir / ('before_' + name)).write_bytes((run / name).read_bytes())
        historical = {k: report.pop(k) for k in ('elapsed_s', 'parameter_overrides', 'parent_output_dir') if k in report}
        report['inherited_parent_metadata'] = historical
        report['elapsed_s'] = None
        report['elapsed_note'] = 'Exported stored experiment qpos; this revision was not timed. Historical elapsed time belongs to the parent.'
        report['parent_output_dir'] = report['profile']['parent_output']
        report['parameter_overrides'] = {
            'posture_cost': report['profile']['posture_cost'],
            'posture_target': 'Previous output joints, fixed during the entire frame; free root excluded',
            'first_frame': 'No posture task; new ground constraints and mapping weights still apply',
            'ground_clearance_target_m': .005,
            'selection': 'Geometric candidate only; hand support, sliding, self-collision and dynamics pending',
            'current_mapping': report['ik_config_path']}
        report['metadata_clarification'] = {'code': str(Path(__file__).relative_to(ROOT)), 'sha256': sha(__file__),
            'old_metadata_preserved_in': str(case_dir.relative_to(ROOT)), 'trajectory_files_unchanged': True}
        save(run / 'report.json', report)
        save(run / 'integrity.json', {p.name: sha(p) for p in run.iterdir() if p.is_file() and p.name != 'integrity.json'})
        assert all(sha(run / name) == h for name, h in integrity.items() if name != 'report.json')
        cases[mid] = {'run': str(run.relative_to(ROOT)), 'frames': len(q), 'fps': 60,
            'first_last_source_indices': [int(indices[0]), int(indices[-1])], 'timestamp_span_s': float(t[-1] - t[0]),
            'all_source_samples_expected_by_stride_retained': True, 'npz_trace_pickle_agree': True,
            'human_and_mapped_position_targets_byte_equal_to_parent': True,
            'independent_full_mesh_min_clearance_m': float(distances.min()),
            'left_right_min_clearance_m': distances.min(axis=0).tolist(),
            'sampled_foot_penetration_frames': int((distances < 0).any(axis=1).sum()),
            'fk_max_abs_difference_m': fk_error, 'max_joint_limit_violation_rad': violation,
            'max_joint_step_deg': float(step.max()), 'peak_joint': str(trace['robot_joint_names'][peak_j]),
            'peak_source_pair': indices[peak_i:peak_i+2].tolist(),
            'peak_review_time_s': t[peak_i:peak_i+2].tolist(),
            'corresponding_human_joint': joint, 'human_world_orientation_step_deg_at_peak': float(source_world_step),
            'file_hashes': {p.name: sha(p) for p in run.iterdir() if p.is_file()},
            'quality_status': 'pending_review'}
    # Finite differences independently check the constraint sign and Jacobian,
    # including an intentionally penetrating pose which must require recovery.
    configuration = mink.Configuration(model)
    penetrating = q[0].copy(); penetrating[2] -= .25
    configuration.update(penetrating)
    limit = GroundPlaneVertexLimit(model, geoms, plane)
    inequality = limit.compute_qp_inequalities(configuration, .002)
    normal = configuration.data.geom_xmat[plane].reshape(3, 3)[:, 2].copy()
    origin = configuration.data.geom_xpos[plane].copy()
    def heights(pose):
        data.qpos[:] = pose; mujoco.mj_forward(model, data)
        return np.concatenate([(world_points(data, g, v) - origin) @ normal for g, _, v in limit.feet])
    h0 = heights(penetrating)
    jac_errors = {}
    for dof in (2, int(model.jnt_dofadr[model.joint('left_ankle_pitch_joint').id])):
        delta = np.zeros(model.nv); delta[dof] = 1e-7
        plus = penetrating.copy(); minus = penetrating.copy()
        mujoco.mj_integratePos(model, plus, delta, 1.)
        mujoco.mj_integratePos(model, minus, -delta, 1.)
        numerical = (heights(plus) - heights(minus)) / 2e-7
        jac_errors[str(dof)] = float(np.max(np.abs(numerical + inequality.G[:, dof])))
    assert max(jac_errors.values()) < 1e-6
    assert inequality.h.min() < 0
    displacement = np.zeros(model.nv); displacement[2] = .005 - h0.min() + .001
    assert (inequality.G @ displacement <= inequality.h + 1e-10).all()
    result = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'code_sha256': sha(__file__),
        'robot_xml_sha256': sha(xml), 'foot_mesh_vertex_counts': list(map(len, full_vertices)),
        'constraint_convex_hull_vertex_count': limit.num_rows, 'cases': cases,
        'constraint_validation': {'finite_difference_step': 1e-7, 'jacobian_max_abs_error_by_dof': jac_errors,
            'penetrating_pose_requires_recovery': True, 'positive_root_z_recovery_satisfies_inequalities': True},
        'environment': {p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'mujoco', 'mink', 'daqp')},
        'scope': 'Full sampled foot meshes, export integrity, source timing retention, FK, joint limits; no dynamics',
        'limitations': ['5 mm is the linearized target; exact minima are measured after nonlinear FK',
            'No support/contact-phase, sliding, whole-body self-collision or continuous-time approval',
            'Large source wrist rotation is not proof that the human fit is correct',
            'No new videos; existing videos belong to earlier versions',
            'No motion outside 88_05 and 90_19 was examined or changed']}
    save(evidence / 'report.json', result)
    public = ROOT / 'evaluation/reports/pair_ground_revision_validation_v1.json'
    if public.exists():
        raise FileExistsError(public)
    save(public, result)
    print(json.dumps({mid: {k: v for k, v in c.items() if k != 'file_hashes'} for mid, c in cases.items()}, indent=2))
    print('Jacobian errors:', jac_errors)


if __name__ == '__main__':
    main()
