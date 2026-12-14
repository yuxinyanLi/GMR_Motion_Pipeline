import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from motion_pipeline.trajectory_rates import generalized_rates


class TrajectoryRatesTests(unittest.TestCase):
    def poses(self):
        q=np.zeros((21,36));q[:,3]=1
        return q

    def test_constant_acceleration(self):
        q=self.poses();t=np.arange(len(q))*.02
        q[:,2]=1+2*t-4.905*t*t
        _,a=generalized_rates(q,.02)
        np.testing.assert_allclose(a[:,2],-9.81,atol=1e-10)

    def test_alternating_displacement_is_not_hidden(self):
        q=self.poses();q[:,0]=.001*(-1.)**np.arange(len(q));q[:,7]=q[:,0]
        _,a=generalized_rates(q,.02)
        self.assertGreater(np.abs(a[:,0]).min(),9.99)
        self.assertGreater(np.abs(a[:,6]).min(),9.99)

    def test_constant_angular_velocity_and_quaternion_sign(self):
        q=self.poses();t=np.arange(len(q))*.02
        q[:,3:7]=Rotation.from_rotvec(np.c_[t*0,t*0,2*t]).as_quat(scalar_first=True)
        v,a=generalized_rates(q,.02)
        np.testing.assert_allclose(v[:,5],2,atol=1e-10)
        np.testing.assert_allclose(a[:,3:6],0,atol=1e-10)
        q[::2,3:7]*=-1
        vv,aa=generalized_rates(q,.02)
        np.testing.assert_allclose(vv,v,atol=1e-10)
        np.testing.assert_allclose(aa,a,atol=1e-10)


if __name__=='__main__':unittest.main()
