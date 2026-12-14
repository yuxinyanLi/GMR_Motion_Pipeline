import unittest
import numpy as np
from scipy import sparse
from motion_pipeline.temporal_ik import TemporalSettings,solve_hinge_trajectory


class SupportGuardTest(unittest.TestCase):
    def test_nonlinear_support_limit_survives_improving_tracking_cost(self):
        x=np.full((6,1),.3)
        def evaluate(q,jacobian):
            height=float((q*q).max());J=sparse.eye(q.size,format='csc') if jacobian else None
            G=sparse.diags(2*q.ravel(),format='csc');h=.1-q.ravel()**2
            return (q-2).ravel(),J,G,h,{'min_variable_mesh_clearance_m':1.,'geometry_violation_squared':float(np.maximum(q*q-.1,0).ravel()@np.maximum(q*q-.1,0).ravel()),'max_support_height_m':height,'support_height_limit_m':.1}
        s=TemporalSettings(dt=.1,free_start=True,free_end=True,iterations=8)
        q,history=solve_hinge_trajectory(x,-3,3,evaluate,s)
        self.assertTrue(any(e['accepted'] for e in history))
        self.assertLessEqual(float((q*q).max()),.10001)


if __name__=='__main__':unittest.main()
