"""Training archives may be float32; optimization perturbations must not be."""
import unittest
import numpy as np
import mujoco
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates


class TrajectoryCoordinatePrecisionTests(unittest.TestCase):
    def test_float32_input_preserves_double_precision_root_perturbations(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body><freejoint/><geom size=".1" mass="1"/>
            <body pos=".2 0 0"><joint/><geom size=".05" mass=".1"/></body>
          </body></worldbody></mujoco>''')
        q=model.qpos0.astype(np.float32)[None];q[0,0]=3.25
        coordinates=TrajectoryCoordinates(model,q,[0],'free')
        plus=coordinates.initial[0].copy();minus=plus.copy();eps=1e-6
        plus[0]+=eps;minus[0]-=eps
        derivative=(coordinates.pose(0,plus)[0]-coordinates.pose(0,minus)[0])/(2*eps)
        self.assertEqual(coordinates.pose(0,plus).dtype,np.float64)
        self.assertAlmostEqual(float(derivative),1.,places=8)


if __name__=='__main__':unittest.main()
