import unittest
import mujoco
import numpy as np
from motion_pipeline.k1_peak_force_fit import K1PeakForceFit
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates


class PhysicalForceJacobian(unittest.TestCase):
    def test_free_root_vertical_acceleration_has_newton_derivative(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body pos="0 0 10"><freejoint/><geom type="box" size=".1 .1 .1"/>
          <body pos="0 0 .3"><joint name="h" axis="0 0 1"/>
          <geom type="box" size=".05 .05 .1"/></body>
        </body></worldbody><actuator><motor joint="h" forcerange="-10 10"/></actuator></mujoco>''')
        poses=np.tile(model.qpos0,(3,1));coordinates=TrajectoryCoordinates(model,poses,[0],'free')
        fitter=K1PeakForceFit(model,coordinates,.02,[1],weight=1.,margin=.015);fitter.deadzone=.8
        fitter.evaluate(coordinates.initial,True)
        raw,jacobian=fitter.physical_linearization
        self.assertAlmostEqual(raw[0,2],1.,places=5)
        self.assertAlmostEqual(jacobian[2,coordinates.dimension+2],-2/(.02**2*9.81),delta=1e-3)
        fitter.deadzone=2.;fitter.linearize_all_forces=True
        residual,objective_J,_=fitter.evaluate(coordinates.initial,True)
        np.testing.assert_allclose(residual,0.,atol=1e-10)
        np.testing.assert_allclose(objective_J.toarray(),0.,atol=1e-10)
        _,protected_J=fitter.physical_linearization
        self.assertAlmostEqual(protected_J[2,coordinates.dimension+2],-2/(.02**2*9.81),delta=1e-3)


if __name__=='__main__':unittest.main()
