import unittest
import numpy as np
from motion_pipeline.support_target_correction import phase_correction


class SupportTargetTests(unittest.TestCase):
    def test_stationary_point_has_no_root_induced_drift_in_phase_core(self):
        t=np.arange(151)*.02;root=np.c_[t,t*0,t*0]
        correction=phase_correction(t,root,[[.2,2]],.1)
        target=.8*.5+.1*root[:,0]+correction[:,0]
        mask=(t>=.3)&(t<=2)
        np.testing.assert_allclose(target[mask],.42,atol=1e-12)
        np.testing.assert_array_equal(correction[:,2],0)
        np.testing.assert_array_equal(correction[t<.2],0)
        np.testing.assert_array_equal(correction[t>2.08],0)

    def test_equal_scales_and_no_phases_leave_targets_unchanged(self):
        t=np.arange(30)*.02;root=np.c_[t,t*t,t]
        np.testing.assert_array_equal(phase_correction(t,root,[[.1,.3]],0),0)
        np.testing.assert_array_equal(phase_correction(t,root,[],.1),0)


if __name__=='__main__':unittest.main()
