import unittest
import numpy as np
from scipy import sparse
from motion_pipeline.temporal_ik import TemporalSettings,solve_hinge_trajectory

class QualityGuardTests(unittest.TestCase):
    def test_improving_objective_does_not_override_nonlinear_quality_guard(self):
        def evaluate(x,jacobian):
            meta={'min_variable_mesh_clearance_m':1.,'quality_guard_ok':bool(np.max(x)<=.1)}
            return (x-2).ravel(),sparse.eye(x.size,format='csc') if jacobian else None,sparse.csc_matrix((0,x.size)),np.array([]),meta
        settings=TemporalSettings(iterations=1,free_start=True,free_end=True,velocity_budget=1000.,acceleration_budget=10000.)
        x,history=solve_hinge_trajectory(np.zeros((4,1)),np.full((4,1),-5.),np.full((4,1),5.),evaluate,settings)
        self.assertTrue(history[0]['accepted']);self.assertGreater(x.max(),0);self.assertLessEqual(x.max(),.1)

if __name__=='__main__':unittest.main()
