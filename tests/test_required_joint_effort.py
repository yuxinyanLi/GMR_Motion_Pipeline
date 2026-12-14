import unittest
import mujoco
import numpy as np
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates
from motion_pipeline.required_joint_effort import RequiredJointEffort


class RequiredEffortTests(unittest.TestCase):
    def make(self,limit):
        m=mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body pos="0 0 2"><freejoint/>
        <geom size=".1" mass="2"/><body pos=".2 0 0"><joint name="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass="1"/>
        </body></body></worldbody><actuator><motor joint="hinge" forcerange="-{limit} {limit}"/></actuator></mujoco>''')
        q=np.tile(m.qpos0,(3,1));q[:,7]=[.1,.12,.13]
        c=TrajectoryCoordinates(m,q,[0],'free')
        return RequiredJointEffort(m,c,.02,[1],['hinge'],weight=1.,target_fraction=.9),c

    def test_effort_gradient_couples_root_and_joint(self):
        fitter,c=self.make(.1);x=c.initial.copy();r,J,_=fitter.evaluate(x,True)
        self.assertGreater(abs(r[0]),1)
        for col in [2,9,13,20]:
            xp=x.copy();xm=x.copy();eps=1e-6;xp.ravel()[col]+=eps;xm.ravel()[col]-=eps
            numeric=(fitter.evaluate(xp,False)[0]-fitter.evaluate(xm,False)[0])/(2*eps)
            self.assertLess(float(abs(numeric-J[:,col].toarray().ravel()).max()),.02)

    def test_within_limit_has_no_soft_excess(self):
        fitter,c=self.make(10000.);r,J,_=fitter.evaluate(c.initial,True)
        np.testing.assert_array_equal(r,0.);self.assertEqual(J.nnz,0)

if __name__=='__main__':unittest.main()
