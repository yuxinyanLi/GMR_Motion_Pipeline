"""A force-fit screen must distinguish physical free fall from unsupported hover."""
import unittest
import mujoco
import numpy as np
from motion_pipeline.force_fit_residual import ForceFitResidual


class UnforcedFlightProjection(unittest.TestCase):
    def test_free_fall_has_zero_required_external_force(self):
        m=mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 -9.81"/>
          <worldbody><geom type="plane" size="2 2 .1"/>
          <body><freejoint/><geom type="sphere" size=".1" mass="2"/>
            <body pos=".15 0 0"><joint name="hinge" type="hinge" axis="0 1 0"/>
              <geom type="sphere" size=".05" mass=".5"/></body>
          </body></worldbody><actuator><motor joint="hinge" forcerange="-10 10"/></actuator></mujoco>''')
        fitter=ForceFitResidual(m,None,.02,[],weight=1.,margin=.015)
        t=np.arange(5)*.02;q=np.tile(m.qpos0,(5,1));q[:,2]=2.+t-.5*9.81*t*t
        fall,points,_=fitter.project(q,2)
        self.assertEqual(len(points),0)
        self.assertLess(float(abs(fall).max()),1e-8)
        q[:,2]=2.
        hover,points,_=fitter.project(q,2)
        self.assertEqual(len(points),0)
        self.assertAlmostEqual(float(hover[2]),1.,places=7)


if __name__=='__main__':unittest.main()
