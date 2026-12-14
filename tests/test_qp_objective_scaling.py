"""Global positive objective scaling must preserve a known constrained optimum."""
import unittest
import numpy as np
from scipy import sparse
from motion_pipeline.temporal_ik import TemporalSettings,solve_hinge_trajectory


class ObjectiveScalingTests(unittest.TestCase):
    def test_bound_constrained_solution_is_unchanged(self):
        def evaluate(x,jacobian):
            return x.ravel()-.5,sparse.eye(x.size,format='csc') if jacobian else None,sparse.csc_matrix((0,x.size)),np.array([]),{'min_variable_mesh_clearance_m':1.,'geometry_violation_squared':0.}
        outputs=[]
        for scale in [1.,.001]:
            settings=TemporalSettings(iterations=12,free_start=True,free_end=True,reference_cost=0.,velocity_cost=0.,acceleration_cost=0.,qp_eps=1e-7,qp_objective_scale=scale)
            x,_=solve_hinge_trajectory(np.zeros((5,1)),np.full((5,1),-1.),np.full((5,1),.25),evaluate,settings)
            self.assertLess(float(np.abs(x-.25).max()),1e-6)
            outputs.append(x)
        self.assertLess(float(np.abs(outputs[0]-outputs[1]).max()),1e-6)


if __name__=='__main__':unittest.main()
