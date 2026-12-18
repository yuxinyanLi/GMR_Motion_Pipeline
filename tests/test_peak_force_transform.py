import unittest
import numpy as np
from motion_pipeline.k1_peak_force_fit import K1PeakForceFit


class PeakForceTransform(unittest.TestCase):
    def test_inactive_residual_does_not_add_an_optimization_target(self):
        fit=object.__new__(K1PeakForceFit);fit.weight=20.;fit.deadzone=.8
        np.testing.assert_array_equal(fit.transform(np.array([.1,.2])),[0.,0.])

    def test_active_transform_gradient_and_zero_deadzone_control(self):
        fit=object.__new__(K1PeakForceFit);fit.weight=20.;fit.deadzone=.8
        r=np.array([1.,.4]);eps=1e-6;norm=np.linalg.norm(r)
        exact=fit.weight*((norm-fit.deadzone)*np.eye(2)+np.outer(r,r)/norm)
        numerical=np.column_stack([(fit.transform(r+eps*np.eye(2)[j])-fit.transform(r-eps*np.eye(2)[j]))/(2*eps) for j in range(2)])
        np.testing.assert_allclose(numerical,exact,atol=1e-8)
        fit.deadzone=0.
        np.testing.assert_allclose(fit.transform(r),fit.weight*norm*r)


if __name__=='__main__':unittest.main()
