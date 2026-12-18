"""Check optional SO(3) interpolation derivatives against independent perturbations."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates


class AnalyticSlerpMaps(unittest.TestCase):
    def test_nonzero_root_rotation_offsets(self):
        class Model:nv=6
        rng=np.random.default_rng(41)
        for _ in range(25):
            q=np.zeros((2,7));q[:,3:7]=Rotation.random(2,random_state=rng).as_quat(scalar_first=True)
            numerical=TrajectoryCoordinates(Model(),q,[],'free')
            analytic=TrajectoryCoordinates(Model(),q,[],'free',analytic_slerp=True)
            x=analytic.initial.copy();x[:,3:6]=rng.normal(0,.2,(2,3));fraction=float(rng.uniform(.02,.98))
            _,A,B=analytic.interpolate(0,fraction,x,True);_,An,Bn=numerical.interpolate(0,fraction,x,True)
            np.testing.assert_allclose(A,An,atol=3e-6,rtol=3e-6)
            np.testing.assert_allclose(B,Bn,atol=3e-6,rtol=3e-6)

    def test_matches_finite_difference_for_relative_rotations(self):
        class Model:nv=6
        rng=np.random.default_rng(12)
        for angle in [0.,1e-8,.2,1.7,np.pi-1e-3]:
            first=Rotation.from_rotvec(rng.normal(size=3));axis=rng.normal(size=3);axis/=np.linalg.norm(axis)
            second=first*Rotation.from_rotvec(axis*angle)
            q=np.zeros((2,7));q[:,3:7]=Rotation.concatenate([first,second]).as_quat(scalar_first=True)
            numeric=TrajectoryCoordinates(Model(),q,[], 'free')
            analytic=TrajectoryCoordinates(Model(),q,[], 'free',analytic_slerp=True)
            x=analytic.initial.copy();x[:,:3]=rng.normal(size=(2,3))
            for fraction in [.01,.3,.5,.9,.99]:
                p,A,B=analytic.interpolate(0,fraction,x,True)
                pn,An,Bn=numeric.interpolate(0,fraction,x,True)
                np.testing.assert_allclose(p,pn,atol=1e-12)
                np.testing.assert_allclose(A,An,atol=2e-6,rtol=2e-6)
                np.testing.assert_allclose(B,Bn,atol=2e-6,rtol=2e-6)


if __name__=='__main__':unittest.main()
