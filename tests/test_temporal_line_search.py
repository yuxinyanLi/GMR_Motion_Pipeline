"""A curved feasible set can require smaller steps than the historical budget."""
import unittest
import numpy as np
from scipy import sparse
from motion_pipeline.temporal_ik import TemporalSettings,solve_hinge_trajectory


class CurvedGeometryLineSearch(unittest.TestCase):
    def test_extended_search_keeps_exact_geometry_and_finds_progress(self):
        initial=np.zeros((3,1))
        def evaluate(x,jacobian):
            clearance=1e-5-float(np.max(x*x))
            return (x.ravel()-1.,sparse.eye(3,format='csc') if jacobian else None,
                    sparse.csc_matrix((0,3)),np.empty(0),
                    {'min_variable_mesh_clearance_m':clearance,
                     'geometry_violation_squared':max(-clearance,0.)**2})
        settings=TemporalSettings(iterations=1,free_start=True,free_end=True,
            velocity_cost=0.,acceleration_cost=0.,reference_cost=0.,trust_radius=2.,
            geometry_tolerance_m=1e-6)
        unchanged,short=solve_hinge_trajectory(initial,-2.,2.,evaluate,settings)
        self.assertFalse(short[0]['accepted'])
        np.testing.assert_array_equal(unchanged,initial)
        settings.line_search_alphas=tuple(2.**(-i) for i in range(13))
        candidate,long=solve_hinge_trajectory(initial,-2.,2.,evaluate,settings)
        self.assertTrue(long[0]['accepted'])
        self.assertGreater(float(candidate.sum()),0.)
        self.assertGreaterEqual(evaluate(candidate,False)[-1]['min_variable_mesh_clearance_m'],-1e-6)


if __name__=='__main__':unittest.main()
