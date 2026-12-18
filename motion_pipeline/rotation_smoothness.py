"""Actual world SO(3) angular rates for a trajectory with relative root offsets.

Temporal penalties on offset coordinates alone do not smooth the underlying
root orientation. These residuals use the composed rotations, with local central
derivatives and a sparse time difference for angular acceleration.
"""
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation


def rotation_smoothness(coordinates, x, dt, velocity_cost, acceleration_cost, jacobian):
    assert coordinates.policy == 'free' and dt > 0
    assert velocity_cost >= 0 and acceleration_cost >= 0
    n, dim = x.shape
    rotations = Rotation.from_quat(np.array([coordinates.pose(i, x[i])[3:7] for i in range(n)]), scalar_first=True)
    omega = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / dt
    difference = sparse.kron(sparse.diags([-np.ones(n-2), np.ones(n-2)], [0, 1],
                            shape=(n-2, n-1), format='csc'), sparse.eye(3), format='csc') / dt
    vw, aw = np.sqrt(velocity_cost), np.sqrt(acceleration_cost)
    residual = np.r_[vw * omega.ravel(), aw * (difference @ omega.ravel())]
    if not jacobian:
        return residual, None
    rows, cols, values = [], [], []
    eps = 2e-6
    for i in range(n):
        for c in range(3, 6):
            plus, minus = x[i].copy(), x[i].copy()
            plus[c] += eps
            minus[c] -= eps
            rp = Rotation.from_quat(coordinates.pose(i, plus)[3:7], scalar_first=True)
            rm = Rotation.from_quat(coordinates.pose(i, minus)[3:7], scalar_first=True)
            edges = []
            if i:
                edges.append((i-1, ((rp * rotations[i-1].inv()).as_rotvec() -
                                    (rm * rotations[i-1].inv()).as_rotvec()) / (2*eps*dt)))
            if i+1 < n:
                edges.append((i, ((rotations[i+1] * rp.inv()).as_rotvec() -
                                  (rotations[i+1] * rm.inv()).as_rotvec()) / (2*eps*dt)))
            for edge, derivative in edges:
                rows.extend((edge*3 + np.arange(3)).tolist())
                cols.extend([i*dim+c]*3)
                values.extend(derivative.tolist())
    jv = sparse.csc_matrix((values, (rows, cols)), shape=((n-1)*3, n*dim))
    return residual, sparse.vstack([vw*jv, aw*difference@jv], format='csc')
