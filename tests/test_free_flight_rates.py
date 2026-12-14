"""A physically known free-flight control for the trajectory-rate diagnostic."""
import unittest
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from motion_pipeline.trajectory_rates import generalized_rates


class FreeFlightRateTests(unittest.TestCase):
    def test_ballistic_articulated_body_needs_no_external_force_or_motor_torque(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco>
          <option gravity="0 0 -9.81"/>
          <worldbody><body name="base"><freejoint/>
            <geom type="sphere" size=".1" mass="2"/>
            <body name="arm" pos=".2 0 0"><joint axis="0 1 0"/>
              <geom type="capsule" size=".04" fromto="0 0 0 .3 0 0" mass="1"/>
            </body>
          </body></worldbody></mujoco>''')
        dt = 1/60
        times = np.arange(30)*dt
        q = np.tile(model.qpos0, (len(times), 1))
        q[:, 2] = 3 - .5*9.81*times**2
        q[:, 3:7] = Rotation.from_euler('xyz', [.2, .3, .4]).as_quat(scalar_first=True)
        q[:, 7] = .3
        velocity, acceleration = generalized_rates(q, dt)
        data = mujoco.MjData(model)
        residuals = []
        for pose, v, a in zip(q, velocity, acceleration):
            data.qpos[:] = pose
            data.qvel[:] = v
            mujoco.mj_forward(model, data)
            inertia = np.zeros(model.nv)
            mujoco.mj_mulM(model, data, inertia, a)
            residuals.append(inertia+data.qfrc_bias-data.qfrc_passive)
        self.assertLess(float(np.abs(residuals).max()), 1e-8)


if __name__ == '__main__':
    unittest.main()
