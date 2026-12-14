"""Replay saved initial poses to locate a paper-IK spike by solver stage.

Writes diagnostics only. The replay must reproduce the saved raw poses before
its stage-specific measurements can be used as evidence.
"""
import argparse
import copy
import csv
import hashlib
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/GMR'))
import mink
import numpy as np
from scipy.spatial.transform import Rotation
from general_motion_retargeting import GeneralMotionRetargeting, params


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--end', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    report = json.loads((a.run / 'report.json').read_text(encoding='utf-8'))
    config = report['config']
    params.ROBOT_XML_DICT['unitree_g1'] = ROOT / config['robot_model']
    params.IK_CONFIG_DICT['smplx']['unitree_g1'] = a.run.resolve() / 'mapping.json'
    with (a.output / 'setup.log').open('w') as f, redirect_stdout(f):
        solver = GeneralMotionRetargeting(src_human='smplx', tgt_robot='unitree_g1',
            actual_human_height=report['human_adapter']['height_proxy_m'], solver=config['solver'],
            damping=config['damping'], use_velocity_limit=False, verbose=False)
    for task in solver.tasks1+solver.tasks2:
        task.lm_damping=float(config.get('frame_task_lm_damping',1.0))
    with np.load(a.run / 'trace.npz') as z:
        human_pos = z['human_positions_m']
        human_rot = z['human_quaternions_wxyz']
        human_names = z['human_joint_names'].tolist()
        names = z['robot_joint_names'].tolist()
        times = z['timestamps_s']
    with np.load(a.run / 'raw_before_height.npz') as z:
        initial = z['initial_qpos_wxyz']
        expected = z['qpos_wxyz']
    assert 0 < a.start < a.end < len(times)
    limits = [mink.ConfigurationLimit(solver.model)]
    dt = float(solver.model.opt.timestep)
    rows, first, final = [], [], []

    def loss(tasks):
        return float(sum(np.dot(t.cost * t.compute_error(solver.configuration),
                                t.cost * t.compute_error(solver.configuration)) for t in tasks))

    for frame in range(a.start, a.end + 1):
        human = {name: (human_pos[frame, j].copy(), human_rot[frame, j].copy())
                 for j, name in enumerate(human_names)}
        solver.update_targets(copy.deepcopy(human), offset_to_ground=False)
        solver.configuration.update(initial[frame])
        for stage, tasks in [(1, solver.tasks1), (2, solver.tasks2)]:
            before = loss(tasks)
            for iteration in range(config['max_solves_per_stage']):
                velocity = mink.solve_ik(solver.configuration, tasks, dt, config['solver'], config['damping'], limits=limits)
                solver.configuration.integrate_inplace(velocity, dt)
                after = loss(tasks)
                rows.append({'frame': frame, 'time_s': float(times[frame]), 'stage': stage,
                             'solve': iteration + 1, 'objective_before': before, 'objective_after': after})
                change = abs(before - after)
                before = after
                if change < config['absolute_objective_change_tolerance']:
                    break
            (first if stage == 1 else final).append(solver.configuration.data.qpos.copy())
    first, final = np.array(first), np.array(final)
    error = float(np.abs(final - expected[a.start:a.end + 1]).max())
    assert error < 1e-8, ('Replay mismatch; do not interpret diagnostic', error)
    final_steps = np.degrees(np.abs(np.diff(final[:, 7:], axis=0)))
    i, j = np.unravel_index(final_steps.argmax(), final_steps.shape)
    frame = a.start + int(i)
    source_changes = {}
    for body in ['pelvis', 'left_shoulder', 'right_shoulder', 'left_wrist', 'right_wrist']:
        k = human_names.index(body)
        r = Rotation.from_quat(human_rot[frame:frame+2, k], scalar_first=True)
        source_changes[body] = {'global_rotation_step_deg': float(np.degrees((r[1] * r[0].inv()).magnitude())),
                                'position_step_m': float(np.linalg.norm(human_pos[frame+1, k] - human_pos[frame, k]))}
    result = {'status': 'reproduced_stage_replay_not_training_acceptance',
              'run': str(a.run), 'run_report_sha256': sha(a.run / 'report.json'),
              'raw_motion_sha256': sha(a.run / 'raw_before_height.npz'), 'code_sha256': sha(__file__),
              'range_inclusive': [a.start, a.end], 'replay_max_abs_coordinate_error': error,
              'peak_frame_pair': [frame, frame+1], 'time_s': float(times[frame]), 'peak_joint': names[j],
              'stage1_joint_values_rad': first[i:i+2, 7+int(j)].tolist(),
              'stage2_joint_values_rad': final[i:i+2, 7+int(j)].tolist(),
              'stage1_step_at_final_peak_deg': float(np.degrees(abs(first[i+1, 7+j] - first[i, 7+j]))),
              'stage2_step_at_final_peak_deg': float(final_steps[i, j]),
              'human_global_changes_at_peak': source_changes,
              'limitations': ['Stage location is evidence; it does not by itself identify the unique root cause.',
                              'Global human orientation increments and robot hinge increments are different quantities.']}
    np.savez_compressed(a.output / 'stages.npz', frame_indices=np.arange(a.start, a.end+1),
                        stage1_qpos_wxyz=first, stage2_qpos_wxyz=final)
    with (a.output / 'iterations.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (a.output / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
