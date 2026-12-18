"""Independent K1 baseline from the human inputs behind the named G1 references.

No G1 poses, contact targets, limits, or force-fit corrections are transferred.
Run with --batch-id a fresh run_* name. All outputs are immutable new folders.
"""
import argparse
import copy
import csv
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/GMR'))
import mink
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting, params
from motion_pipeline.plane_geometry import PlaneGeometry
from motion_pipeline.smplx_adapter import load_human_frames

PAIRS = [
    ('90_19', '01_run_up_backflip', 'run_20261213_training_adapt_trial_v2',
     'be65fd7e171da057efe08946e399adfbd41435e02340359f6c0a0d711e80ae0b'),
    ('85_14', '06_multiple_backflips', 'run_20261214_full_balanced_trial_v1',
     '0816de1bec17a878236f920bba16c1d9f5f7056d44f60226a4845e78b054fe04'),
]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def csv_write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(clip, category, version, expected, batch, max_solves=10, root_orientation_cost=None):
    parent = ROOT / 'projects' / category / 'outputs/unitree_g1' / ('cmu_' + clip) / version
    anchor = parent / 'supermimic_reference' / f'cmu{clip}_G1_50fps.npz'
    assert sha(anchor) == expected, 'Named G1 anchor changed'
    report = json.loads((parent / 'report.json').read_text(encoding='utf-8'))
    variant = report.get('human_input_variant')
    source = ROOT / variant['corrected_source'] if variant else Path(report['source_path'])
    if variant:
        for name, digest in variant['input_hashes'].items():
            assert sha(ROOT / name) == digest, name
    else:
        assert sha(source) == report['source']['sha256']
    with np.load(parent / 'trace.npz', allow_pickle=False) as z:
        times = z['timestamps_s'].copy()
        indices = z['source_frame_indices'].copy()
        old_hp = z['human_positions_m'].copy()
        old_hq = z['human_quaternions_wxyz'].copy()
        old_names = z['human_joint_names'].tolist()
    assert np.allclose(np.diff(times), .02)
    with np.load(anchor, allow_pickle=False) as z:
        assert len(z['joint_pos']) == len(times) and float(z['fps'][0]) == 50
    spec = json.loads((ROOT / 'configs/models.local.json').read_text('utf-8'))['smplx']
    frames, hp, hq, hn, parents, adapter = load_human_frames(source, spec, ROOT, indices)
    assert hn == old_names
    fk_difference = float(np.max(np.abs(hp - old_hp)))
    quat_difference = float(np.max(1 - np.abs(np.sum(hq * old_hq, axis=-1))))
    assert fk_difference < 5e-6 and quat_difference < 1e-6
    xml = ROOT / 'third_party/GMR/assets/booster_k1/K1_serial.xml'
    mapping_path = ROOT / 'configs/retargeting/smplx_to_k1.json'
    mapping = json.loads(mapping_path.read_text('utf-8'))
    if root_orientation_cost is not None:
        for table in ['ik_match_table1','ik_match_table2']:
            mapping[table]['Trunk'][2]=root_orientation_cost
    out = ROOT / 'projects' / category / 'outputs/booster_k1' / ('cmu_' + clip) / batch
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'mapping.json', mapping)
    shutil.copyfile(__file__, out / 'producer.py')
    shutil.copyfile(xml, out / 'model_snapshot.xml')
    params.ROBOT_XML_DICT['booster_k1'] = xml
    params.IK_CONFIG_DICT['smplx']['booster_k1'] = out / 'mapping.json'
    with (out / 'setup.log').open('w') as f, redirect_stdout(f):
        solver = GeneralMotionRetargeting('smplx', 'booster_k1',
            actual_human_height=adapter['height_proxy_m'], solver='daqp', damping=.5,
            verbose=False, use_velocity_limit=False)
    m = solver.model
    assert m.nq == 29 and m.nv == 28 and m.nu == 22
    names = [m.joint(i).name for i in range(1, m.njnt)]
    assert all(m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE for i in range(1, m.njnt))
    assert all(entry[1] == 0 for entry in mapping['ik_match_table1'].values())
    dt = float(m.opt.timestep)
    rows, raw, starts, targets = [], [], [], []

    def loss(tasks):
        return float(sum(np.dot(task.cost * task.compute_error(solver.configuration),
                                task.cost * task.compute_error(solver.configuration)) for task in tasks))

    for i, human in enumerate(frames):
        solver.update_targets(copy.deepcopy(human), offset_to_ground=False)
        if i == 0:
            pos, quat = solver.scaled_human_data['pelvis']
            yaw = Rotation.from_quat(quat, scalar_first=True).as_euler('ZYX')[0]
            q0 = m.qpos0.copy()
            q0[:3] = pos
            q0[3:7] = Rotation.from_euler('z', yaw).as_quat(scalar_first=True)
            solver.configuration.update(q0)
        else:
            assert np.array_equal(solver.configuration.data.qpos, raw[-1])
        starts.append(solver.configuration.data.qpos.copy())
        for stage, tasks in [(1, solver.tasks1), (2, solver.tasks2)]:
            before = loss(tasks)
            for iteration in range(max_solves):
                velocity = mink.solve_ik(solver.configuration, tasks, dt, 'daqp', .5,
                                         limits=solver.ik_limits)
                solver.configuration.integrate_inplace(velocity, dt)
                after = loss(tasks)
                stop = abs(before - after) < .001
                rows.append(dict(frame=i, time_s=float(times[i]), stage=stage,
                                 solve=iteration + 1, objective_before=before,
                                 objective_after=after, stopped_by_tolerance=stop))
                before = after
                if stop:
                    break
        raw.append(solver.configuration.data.qpos.copy())
        targets.append(np.stack([solver.scaled_human_data[n][0] for n in solver.human_scale_table]))
        if (i + 1) % 100 == 0:
            print(f'{clip}: IK {i + 1}/{len(times)}', flush=True)
    raw = np.asarray(raw)
    data = mujoco.MjData(m)
    raw_min = float('inf')
    for pose in raw:
        data.qpos[:] = pose
        mujoco.mj_forward(m, data)
        raw_min = min(raw_min, float(data.xpos[1:, 2].min()))
    q = raw.copy()
    q[:, 2] -= raw_min
    assert np.isfinite(q).all()
    np.savez_compressed(out / 'raw_before_height.npz', qpos_wxyz=raw,
                        initial_qpos_wxyz=np.asarray(starts), timestamps_s=times)
    np.savez_compressed(out / 'robot_motion.npz', qpos_wxyz=q, timestamps_s=times,
        source_frame_indices=indices, joint_names=np.array(names), fps=np.array([50.]),
        root_pos=q[:, :3], root_quat_wxyz=q[:, 3:7], dof_pos=q[:, 7:])
    with (out / 'robot_motion.pkl').open('wb') as f:
        pickle.dump(dict(fps=50., root_pos=q[:, :3], root_rot=q[:, [4, 5, 6, 3]],
                         dof_pos=q[:, 7:], local_body_pos=None, link_body_list=None), f)
    np.savez_compressed(out / 'trace.npz', qpos_wxyz=q, timestamps_s=times,
        source_frame_indices=indices, human_positions_m=hp, human_quaternions_wxyz=hq,
        human_joint_names=np.array(hn), human_parents=parents,
        scaled_target_positions_m=np.asarray(targets),
        scaled_target_names=np.array(list(solver.human_scale_table)))
    # Robot-independent field names only; no claim of K1 training-loader compatibility.
    rotations = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    omega = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / .02
    omega = np.vstack([omega[0], (omega[:-1] + omega[1:]) / 2, omega[-1]])
    ref = out / 'reference'
    ref.mkdir()
    reference = ref / f'cmu{clip}_K1_50fps.npz'
    np.savez_compressed(reference, fps=np.array([50.]), joint_names=np.array(names),
        joint_pos=q[:, 7:].astype(np.float32), joint_vel=np.gradient(q[:, 7:], .02, axis=0).astype(np.float32),
        root_pos_w=q[:, :3].astype(np.float32), root_quat_w=q[:, 3:7].astype(np.float32),
        root_lin_vel_w=np.gradient(q[:, :3], .02, axis=0).astype(np.float32),
        root_ang_vel_w=omega.astype(np.float32))
    csv_write(out / 'iterations.csv', rows)
    geometry = PlaneGeometry(m)
    checks, residuals = [], []
    for i, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_forward(m, data)
        violation = np.maximum(m.jnt_range[1:, 0] - pose[7:], pose[7:] - m.jnt_range[1:, 1])
        robot_contacts = [float(c.dist) for c in data.contact if m.geom_bodyid[c.geom1] and m.geom_bodyid[c.geom2]]
        minz = min(geometry.lowest(data, g)[0] for g in geometry.geoms)
        err = []
        for body, entry in mapping['ik_match_table2'].items():
            target = targets[i][list(solver.human_scale_table).index(entry[0])]
            err.append(float(np.linalg.norm(data.xpos[m.body(body).id] - target)))
        residuals.extend(err)
        checks.append(dict(frame=i, time_s=float(times[i]), minimum_surface_z_m=minz,
            joint_limit_violation_rad=max(0., float(violation.max())),
            self_contact_count=len(robot_contacts), minimum_self_contact_m=min(robot_contacts, default=0.),
            mean_stage2_position_error_m=float(np.mean(err))))
    csv_write(out / 'frames.csv', checks)
    summary = dict(frames=len(q), fps=50, timestamp_span_s=float(times[-1] - times[0]),
        joint_count=len(names), qpos_width=m.nq, finite=bool(np.isfinite(q).all()),
        max_quaternion_norm_error=float(np.max(abs(np.linalg.norm(q[:, 3:7], axis=1) - 1))),
        max_joint_limit_violation_rad=max(x['joint_limit_violation_rad'] for x in checks),
        minimum_surface_z_m=min(x['minimum_surface_z_m'] for x in checks),
        ground_penetration_frames=sum(x['minimum_surface_z_m'] < -1e-5 for x in checks),
        self_contact_frames=sum(x['minimum_self_contact_m'] < -1e-5 for x in checks),
        deepest_self_contact_m=min(x['minimum_self_contact_m'] for x in checks),
        max_joint_step_deg=float(np.rad2deg(np.abs(np.diff(q[:, 7:], axis=0))).max()),
        max_joint_velocity_rad_s=float(np.abs(np.diff(q[:, 7:], axis=0) / .02).max()),
        mean_stage2_position_error_m=float(np.mean(residuals)))
    write(out / 'quality_summary.json', summary)
    assets = [xml] + sorted((xml.parent / 'meshes').glob('*'))
    provenance = [anchor, parent / 'report.json', parent / 'trace.npz', source,
        mapping_path, Path(__file__), ROOT / 'motion_pipeline/smplx_adapter.py',
        ROOT / 'motion_pipeline/plane_geometry.py', ROOT / 'assets/body_models/smplx/SMPLX_MALE.pkl',
        ROOT / 'third_party/GMR/general_motion_retargeting/motion_retarget.py'] + assets
    hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in provenance if p.is_file()}
    write(out / 'report.json', dict(created_at=datetime.now(timezone.utc).isoformat(),
        motion_id='cmu:' + clip, robot='booster_k1', source_human=str(source.relative_to(ROOT)),
        g1_anchor=str(anchor.relative_to(ROOT)), input_hashes=hashes,
        gmr_commit=subprocess.check_output(['git', '-C', str(ROOT / 'third_party/GMR'), 'rev-parse', 'HEAD'], text=True).strip(),
        human_adapter=adapter, recomputed_human_fk_difference_m=fk_difference,
        recomputed_human_quat_difference=quat_difference,
        method='K1-specific sequential two-stage differential IK baseline; no G1 trajectory adaptation copied',
        parameters=dict(solver='daqp', damping=.5, frame_task_lm=1., max_solves_per_stage=max_solves,
            root_orientation_cost_override=root_orientation_cost,
            absolute_squared_objective_change_tolerance=.001, integration_dt_s=dt,
            sampling_dt_s=.02, previous_frame_initialization=True,
            first_pose='scaled human pelvis position and aligned yaw; default K1 hinges',
            height_policy='one constant shift based on whole-clip minimum nonworld body-origin Z',
            root_z_shift_m=-raw_min),
        conventions=dict(position='metres, world Z up', quaternion='wxyz except GMR pickle root_rot xyzw',
                         joints='K1 XML joint order, radians', angular_velocity='world rad/s'),
        paper_disclosures=['Numeric costs/offsets/scales use existing pinned K1 mapping, not paper-published calibration',
            'K1 upstream stage1 has zero position costs including feet and hands; retained and disclosed',
            'Sequential driver uses the recorded solve budget and absolute weighted squared objective change; differs from upstream retarget loop',
            'Root-priority or increased-budget options are explicit K1 numerical controls, not paper-published parameters'],
        limitations=['K1 baseline is not the G1 training-adapted motion copied to a different robot',
            'Body-origin height alignment does not guarantee collision/visual surfaces above ground',
            'Saved-frame collision and range screen only; continuous contact/dynamics/tracking not validated',
            'Generic 22-joint reference schema, not validated against any K1 training environment'],
        training_eligible=False, quality=summary, reference_sha256=sha(reference),
        package_versions={p:__import__('importlib.metadata', fromlist=['version']).version(p)
                          for p in ['mujoco', 'mink', 'numpy', 'scipy', 'daqp', 'smplx']}))
    with np.load(reference, allow_pickle=False) as z:
        assert z['joint_pos'].shape == (len(q), 22)
        assert np.array_equal(z['joint_names'], names)
        assert np.array_equal(z['joint_pos'], q[:, 7:].astype(np.float32))
    assert sha(anchor) == expected
    write(out / 'integrity.json', {p.relative_to(out).as_posix(): sha(p)
        for p in sorted(out.rglob('*')) if p.is_file()})
    print(json.dumps({'clip': clip, 'output': str(out.relative_to(ROOT)), **summary}), flush=True)
    return dict(motion_id='cmu:' + clip, output_dir=out.relative_to(ROOT).as_posix(),
        reference=reference.relative_to(ROOT).as_posix(), sha256=sha(reference),
        training_eligible=False, **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-id', required=True)
    parser.add_argument('--max-solves',type=int,default=10)
    parser.add_argument('--root-orientation-cost',type=float)
    args = parser.parse_args()
    if not args.batch_id.startswith('run_') or Path(args.batch_id).name != args.batch_id:
        raise ValueError('Use a fresh run_* directory name')
    torch.set_num_threads(2)
    results = [run(*pair, args.batch_id,args.max_solves,args.root_orientation_cost) for pair in PAIRS]
    index = ROOT / 'data/indexes/retargeting' / args.batch_id
    index.mkdir(parents=True, exist_ok=False)
    write(index / 'manifest.json', dict(robot='booster_k1', references=results,
        scope='new K1 baseline; not training admission', training_started=False))
    write(ROOT / 'evaluation/reports' / (args.batch_id + '_summary.json'), results)


if __name__ == '__main__':
    main()
