"""The diagnostic must retain motor saturation as a residual, not an invented force."""
import unittest
import numpy as np
from scripts.screen_cmu90_19_inverse_dynamics import bounded_cone_projection


class DiagnosticProjectionTests(unittest.TestCase):
    def test_static_force_and_overloaded_motor_are_separated(self):
        force=np.zeros((7,3));force[:3]=np.eye(3);B=np.zeros((7,1));B[6,0]=1.
        required=np.array([0.,0.,20.,0.,0.,0.,10.]);scales=np.array([20.,20.,20.,10.,10.,10.,5.])
        residual,tau,forces=bounded_cone_projection(required,force,B,np.array([5.]),20.,scales,[.6])
        self.assertLess(float(np.abs(residual[:6]).max()),1e-8)
        self.assertAlmostEqual(float(residual[6]),1.,places=8)
        self.assertAlmostEqual(float(tau[0]),1.,places=8)
        self.assertAlmostEqual(float(forces[0,2]),20.,places=8)
        self.assertLessEqual(float(abs(forces[0,0])+abs(forces[0,1])),.6*float(forces[0,2])+1e-8)


if __name__=='__main__':unittest.main()
