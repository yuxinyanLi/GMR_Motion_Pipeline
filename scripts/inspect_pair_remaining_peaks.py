"""Separate source-observation changes from remaining robot joint changes.

Only 88_05/90_19, read-only. A marker triangle is a diagnostic hand frame,
not an anatomical calibration or a ground-truth SMPL-X orientation.
"""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def angle(a, b):
    return float(np.degrees((a.inv() * b).magnitude()))


def main():
    output = ROOT / 'evaluation/diagnostics/pair_remaining_peaks_v1'
    output.mkdir(exist_ok=False)
    xml = ROOT / 'third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'
    model = mujoco.MjModel.from_xml_path(str(xml)); data = mujoco.MjData(model)
    cases = {}
    for mid, side in [('88_05', 'left'), ('90_19', 'right')]:
        run = ROOT / f'projects/01_run_up_backflip/outputs/unitree_g1/cmu_{mid}/run_20261212_pair_ground_v2'
        report = json.loads((run / 'report.json').read_text(encoding='utf-8'))
        with np.load(run / 'trace.npz', allow_pickle=False) as z:
            trace = {k: z[k].copy() for k in z.files}
        source = Path(report['source_path'])
        with np.load(source, allow_pickle=False) as z:
            labels = z['labels'].tolist(); markers = z['markers']
        q = trace['qpos_wxyz']; names = trace['robot_joint_names'].tolist()
        steps = np.degrees(np.abs(np.diff(q[:, 7:], axis=0)))
        k, j = np.unravel_index(steps.argmax(), steps.shape)
        indices = trace['source_frame_indices']; stride = report['time']['stride']
        hn = trace['human_joint_names'].tolist(); tn = trace['scaled_target_names'].tolist()
        letter = side[0].upper(); marker_names = [letter + n for n in ('IWR', 'OWR', 'FIN')]
        def marker_frame(index):
            inner, outer, finger = [markers[index, labels.index(n)] for n in marker_names]
            forward = finger - (inner + outer) / 2
            lateral = outer - inner
            lengths = [np.linalg.norm(forward), np.linalg.norm(lateral)]
            if min(lengths) < .005:
                raise ValueError('Degenerate marker lengths')
            x = forward / lengths[0]; y = lateral - x * np.dot(lateral, x)
            ratio = float(np.linalg.norm(y) / lengths[1])
            if ratio < .1:
                raise ValueError('Nearly collinear marker triangle')
            y /= np.linalg.norm(y)
            return Rotation.from_matrix(np.column_stack([x, y, np.cross(x, y)])), ratio
        rows = []
        for frame in range(max(0, k - 5), min(len(q) - 1, k + 5)):
            a, b = map(int, indices[frame:frame+2])
            m0, ratio0 = marker_frame(a); m1, ratio1 = marker_frame(b)
            h = Rotation.from_quat(trace['human_quaternions_wxyz'][frame:frame+2, hn.index(side + '_wrist')], scalar_first=True)
            ti = tn.index(side + '_wrist')
            targets = trace['scaled_target_positions_m'][frame:frame+2, ti]
            row = {'output_frame_before': frame, 'source_before': a, 'source_after': b,
                'time_before_s': float(trace['timestamps_s'][frame]),
                'human_wrist_world_rotation_step_deg': angle(h[0], h[1]),
                'marker_hand_frame_rotation_step_deg': angle(m0, m1),
                'marker_triangle_min_sin_angle': min(ratio0, ratio1),
                'mapped_wrist_position_step_m': float(np.linalg.norm(targets[1] - targets[0])),
                'largest_robot_joint_step_deg': float(steps[frame].max()),
                'largest_robot_joint': names[int(steps[frame].argmax())]}
            for marker in marker_names:
                mi = labels.index(marker)
                row[marker + '_displacement_m'] = float(np.linalg.norm(markers[b, mi] - markers[a, mi]))
            for suffix in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'):
                name = side + '_' + suffix + '_joint'; jn = names.index(name)
                row[suffix + '_step_deg'] = float(np.degrees(q[frame+1, jn+7] - q[frame, jn+7]))
            for label, qi in [('before', frame), ('after', frame+1)]:
                data.qpos[:] = q[qi]; mujoco.mj_forward(model, data)
                pitch = model.joint(side + '_shoulder_pitch_joint').id
                yaw = model.joint(side + '_shoulder_yaw_joint').id
                row['shoulder_pitch_yaw_axis_dot_' + label] = float(data.xaxis[pitch] @ data.xaxis[yaw])
            rows.append(row)
        with (output / (mid + '_peak_window.csv')).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        cases[mid] = {'run': str(run.relative_to(ROOT)), 'source_sha256': sha(source),
            'trace_sha256': sha(run / 'trace.npz'), 'report_sha256': sha(run / 'report.json'),
            'peak': next(row for row in rows if row['output_frame_before'] == k),
            'time_stride': stride, 'hypothesis_status': 'not_causally_proven',
            'interpretation': ('Raw marker observations and human fitted orientation both change sharply. This does not validate the fit or prove the motion is physically correct.'
                if mid == '88_05' else 'Near-stationary wrist target accompanies large compensating shoulder joint changes. Shoulder pitch/yaw axes are nearly parallel shortly before the peak. IK configuration/path sensitivity is a hypothesis; full task conflicts and redundancy still need counterfactual verification.')}
    result = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'code_sha256': sha(__file__),
        'robot_xml_sha256': sha(xml), 'cases': cases,
        'marker_frame_definition': 'x=normalized(FIN-midpoint(IWR,OWR)); y=normalized(OWR-IWR projected perpendicular to x); z=cross(x,y)',
        'limitations': ['No anatomical marker calibration, occlusion/relabeling approval, or fit accuracy conclusion',
            'Raw marker rotation is not directly a wrist joint angle',
            'Joint-axis near-alignment is not proof of full end-effector Jacobian singularity',
            'No retargeting, smoothing, source changes, videos, or other motions']}
    (output / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({mid: case['peak'] for mid, case in cases.items()}, indent=2))


if __name__ == '__main__':
    main()
