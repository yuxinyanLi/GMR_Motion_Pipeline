"""Whole-clip root-only Newton necessary-condition control, not admission.

Fix joints/orientations; translation shifts COM and every surface equally.
Constrain sampled floor height and retain the nearest existing support within
15mm. Enforce a floor-force friction pyramid on COM second differences. This
does not constrain moment balance, motor effort or prove actual contacts.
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
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation, Slerp
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.temporal_ik import derivative_operators


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, args.output / 'producer.py')
    xml = ROOT / 'third_party/GMR/assets/booster_k1/K1_serial.xml'
    model = mujoco.MjModel.from_xml_path(str(xml)); data = mujoco.MjData(model)
    geometry = PlaneGeometry(model)
    physical = [g for g in geometry.geoms if model.geom_contype[g] or model.geom_conaffinity[g]]
    assert np.allclose(model.geom_friction[:, 0], 1.)
    records = []
    for item in json.loads(args.index.read_text('utf-8'))['references']:
        folder = ROOT / item['output_dir']; source = folder / 'robot_motion.npz'
        with np.load(source) as z:
            archive = {key: z[key].copy() for key in z.files}
        q = archive['qpos_wxyz']; n = len(q); times = archive['timestamps_s']
        com = []
        for pose in q:
            data.qpos[:] = pose; mujoco.mj_forward(model, data)
            com.append(data.subtree_com[0].copy())
        com = np.array(com)
        D1, D2 = derivative_operators(n, 3, .02)
        accel = (D2 @ com.ravel()).reshape(-1, 3)
        # Four faces of |Fx|+|Fy| <= Fz for mu=1; Fz>=0 follows.
        cone = sparse.kron(sparse.eye(n - 2), sparse.csc_matrix(
            [[sx, sy, -1.] for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]]), format='csc')
        Gforce = cone @ D2
        upper_force = np.tile([9.81] * 4, n - 2) - cone @ accel.ravel()
        rows = []; cols = []; vals = []; lower = []; upper = []
        dense_t = np.arange((n - 1) * 4 + 1) / 200
        rotations = Slerp(times, Rotation.from_quat(q[:, 3:7], scalar_first=True))(dense_t)
        for k, t in enumerate(dense_t):
            i = min(k // 4, n - 2); f = (k - i * 4) / 4
            pose = (1 - f) * q[i] + f * q[i + 1]
            pose[3:7] = rotations[k].as_quat(scalar_first=True)
            data.qpos[:] = pose; mujoco.mj_forward(model, data)
            low = min(geometry.lowest(data, g)[0] for g in geometry.geoms)
            near = min(geometry.lowest(data, g)[0] for g in physical)
            row = len(lower)
            rows.extend([row, row]); cols.extend([i * 3 + 2, (i + 1) * 3 + 2]); vals.extend([1 - f, f])
            lower.append(.0001 - low)
            upper.append(.015 - near if near <= .015 else np.inf)
        ground = sparse.csc_matrix((vals, (rows, cols)), shape=(len(lower), n * 3))
        I = sparse.eye(n * 3, format='csc')
        bound_lo = np.full((n, 3), -.15); bound_hi = np.full((n, 3), .15)
        bound_lo[:2] = bound_hi[:2] = 0.; bound_lo[-2:] = bound_hi[-2:] = 0.
        seed_v = D1 @ q[:, :3].ravel(); seed_a = D2 @ q[:, :3].ravel()
        A = sparse.vstack([I, ground, Gforce, D1, D2], format='csc')
        lo = np.r_[bound_lo.ravel(), lower, np.full(Gforce.shape[0], -np.inf), -5 - seed_v, -150 - seed_a]
        hi = np.r_[bound_hi.ravel(), upper, upper_force, 5 - seed_v, 150 - seed_a]
        P = 20 * I + .00001 * D2.T @ D2 + .001 * D1.T @ D1
        linear = .00001 * D2.T @ (D2 @ com.ravel())
        solver = osqp.OSQP()
        solver.setup(P=sparse.triu(P, format='csc'), q=linear, A=A, l=lo, u=hi,
            eps_abs=1e-7, eps_rel=1e-7, max_iter=100000, polishing=True, verbose=False)
        answer = solver.solve()
        report = dict(motion_id=item['motion_id'], status=answer.info.status,
            primal_residual=float(answer.info.prim_res), training_eligible=False,
            input_hashes={source.relative_to(ROOT).as_posix(): sha(source), xml.as_posix(): sha(xml)},
            method=__doc__, root_position_bound_m=.15, nearest_support_height_max_m=.015,
            root_translation_research_budgets=dict(velocity_m_s=5., acceleration_m_s2=150.))
        if answer.info.status_val in (1, 2) and answer.info.prim_res < 1e-4:
            delta = answer.x.reshape(n, 3); result = q.copy(); result[:, :3] += delta
            archive['qpos_wxyz'] = result
            dest = args.output / item['motion_id'].replace(':', '_'); dest.mkdir()
            np.savez_compressed(dest / 'motion.npz', **archive)
            report.update(motion=(dest / 'motion.npz').relative_to(ROOT).as_posix(),
                root_change_max_m=float(abs(delta).max()),
                nominal_com_cone_violation_max_m_s2=float(max(0., (cone @ (D2 @ (com + delta).ravel()) - 9.81).max())),
                joints_and_root_rotations_unchanged=True,
                limitations='Necessary translational condition only; actual force fit, no-support air motion, moment balance and fidelity still require review')
        records.append(report)
    (args.output / 'report.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
