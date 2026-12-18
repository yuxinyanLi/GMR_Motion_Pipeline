import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from motion_pipeline.rotation_smoothness import rotation_smoothness


class Coordinates:
    policy = 'free'

    def __init__(self, rotation):
        self.rotation = rotation

    def pose(self, i, x):
        return np.r_[x[:3], (self.rotation[i]*Rotation.from_rotvec(x[3:6])).as_quat(scalar_first=True)]


class RotationSmoothnessTests(unittest.TestCase):
    def test_directional_derivative_nonzero_offsets(self):
        rng = np.random.default_rng(31)
        coords = Coordinates(Rotation.from_rotvec(rng.normal(size=(8, 3))*.2))
        x = rng.normal(size=(8, 8))*.05
        direction = rng.normal(size=x.shape)
        r, j = rotation_smoothness(coords, x, .02, .02, .001, True)
        eps = 1e-7
        numerical = (rotation_smoothness(coords, x+eps*direction, .02, .02, .001, False)[0] -
                     rotation_smoothness(coords, x-eps*direction, .02, .02, .001, False)[0])/(2*eps)
        np.testing.assert_allclose(j@direction.ravel(), numerical, rtol=3e-6, atol=2e-5)
        self.assertGreater(np.linalg.norm(r), 0)

    def test_constant_speed_has_zero_acceleration_even_with_zero_offsets(self):
        coords = Coordinates(Rotation.from_rotvec(np.arange(8)[:, None]*np.array([[0., 0., .1]])))
        r, _ = rotation_smoothness(coords, np.zeros((8, 6)), .02, 0., 1., False)
        np.testing.assert_allclose(r, 0., atol=1e-10)
        # Offset acceleration is zero for this discontinuous baseline as well,
        # but actual composed angular acceleration must detect it.
        angles = np.array([0., .1, .2, .3, .5, .7, .9, 1.1])
        coords = Coordinates(Rotation.from_rotvec(angles[:, None]*np.array([[0., 0., 1.]])))
        r, _ = rotation_smoothness(coords, np.zeros((8, 6)), .02, 0., 1., False)
        self.assertGreater(np.linalg.norm(r), 200.)
