"""Compare observed and original-fit marker triangles at the 90_19 wrist peak.

The two marker arrays have DIFFERENT label orders. No pickle fields are loaded,
no orientation correction is inferred, and no motion is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def triangle_rotation(points, names):
    inner, outer, finger = [points[:, names.index(n)] for n in ['RIWR', 'ROWR', 'RFIN']]
    width = outer - inner
    x = width / np.linalg.norm(width, axis=1)[:, None]
    plane = np.cross(x, finger - (inner + outer) / 2)
    altitude = np.linalg.norm(plane, axis=1)
    assert altitude.min() > 1e-5
    z = plane / altitude[:, None]
    y = np.cross(z, x)
    return Rotation.from_matrix(np.stack([x, y, z], axis=2)), altitude


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    source = ROOT / 'projects/01_run_up_backflip/motions/90_19_stageii.npz'
    trace = ROOT / 'projects/01_run_up_backflip/outputs/unitree_g1/cmu_90_19/run_20261213_paper_training_damp50_v1/trace.npz'
    with np.load(source, allow_pickle=False) as z:
        names = z['labels'].tolist()
        latent = z['latent_labels'].tolist()
        observed = z['markers']
        simulated = z['markers_sim'][:, [latent.index(n) for n in names]]
    with np.load(trace, allow_pickle=False) as z:
        hnames = z['human_joint_names'].tolist()
        wrist = Rotation.from_quat(z['human_quaternions_wxyz'][:, hnames.index('right_wrist')], scalar_first=True)
    ro, altitude = triangle_rotation(observed, names)
    rs, _ = triangle_rotation(simulated, names)
    errors = np.linalg.norm(observed - simulated, axis=2)
    pairs = []
    for start in range(778, 787, 2):
        end = start + 2
        pairs.append({'source_pair': [start, end],
                      'observed_triangle_step_deg': float(np.degrees((ro[end] * ro[start].inv()).magnitude())),
                      'original_fit_triangle_step_deg': float(np.degrees((rs[end] * rs[start].inv()).magnitude())),
                      'smplx_global_wrist_step_deg': float(np.degrees((wrist[end//2] * wrist[start//2].inv()).magnitude()))})
    result = {'status': 'input_orientation_discrepancy_requires_attachment_and_fit_review',
              'source_sha256': sha(source), 'trace_sha256': sha(trace), 'code_sha256': sha(__file__),
              'observed_labels': names, 'simulated_labels_before_reordering': latent,
              'marker_alignment': 'markers uses labels; markers_sim uses latent_labels; aligned explicitly by label',
              'markers': ['RIWR', 'ROWR', 'RFIN'], 'pairs': pairs,
              'marker_point_errors_m_at_source782_784': {n: errors[[782, 784], names.index(n)].tolist() for n in ['RIWR', 'ROWR', 'RFIN']},
              'all_marker_euclidean_rmse_m_at_source782_784': np.sqrt(np.mean(errors[[782, 784]]**2, axis=1)).tolist(),
              'triangle_altitude_m_at_source782_784': altitude[[782, 784]].tolist(),
              'limitations': ['Marker triangle is a geometric proxy, not a calibrated rigid hand coordinate frame.',
                              'Original simulated markers are supplied MoSh fit outputs, not newly generated SMPL-X vertices.',
                              'Small marker position errors can allow large orientation differences on a small lever arm.',
                              'Disagreement is an input-fit diagnostic; it does not certify the correct replacement orientation.',
                              'Earlier exploratory v1 did not compare simulated triangles; use this label-aligned v2 for the comparison.']}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'peak': pairs[2], 'point_errors_m': result['marker_point_errors_m_at_source782_784']}, indent=2))


if __name__ == '__main__':
    main()
