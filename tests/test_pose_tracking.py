import unittest
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates
from motion_pipeline.pose_tracking import pose_tracking,point_tracking


class PoseTrackingTests(unittest.TestCase):
    def test_full_directional_derivative(self):
        model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/><body name="tip" pos=".2 .1 0"><joint axis="0 1 0"/><geom type="sphere" pos=".1 0 0" size=".05"/></body></body></worldbody></mujoco>')
        rng=np.random.default_rng(12)
        q=np.tile(model.qpos0,(4,1));q[:,3:7]=Rotation.from_rotvec(rng.normal(size=(4,3))*.3).as_quat(scalar_first=True)
        c=TrajectoryCoordinates(model,q,[0],'free');x=c.initial+rng.normal(size=c.initial.shape)*.03
        tasks=[(model.body('tip').id,rng.normal(size=(4,3))*.1,Rotation.from_rotvec(rng.normal(size=(4,3))*.3),True,True)]
        v=rng.normal(size=x.shape);r,j=pose_tracking(model,c,x,tasks,400.,100.,True);eps=1e-7
        numeric=(pose_tracking(model,c,x+eps*v,tasks,400.,100.,False)[0]-pose_tracking(model,c,x-eps*v,tasks,400.,100.,False)[0])/(2*eps)
        np.testing.assert_allclose(j@v.ravel(),numeric,atol=2e-6,rtol=2e-6)

    def test_material_point_directional_derivative(self):
        m=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="b"><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
        c=TrajectoryCoordinates(m,np.tile(m.qpos0,(3,1)),[],'free')
        x=c.initial.copy();x[:,3:6]=[.2,-.3,.4];v=np.arange(18).reshape(3,6)/10
        tasks=[(1,m.body('b').id,np.array([.1,.2,-.2]),np.array([.3,.2,.1]),.7)]
        _,j=point_tracking(m,c,x,tasks,4000.,True);eps=1e-7
        numeric=(point_tracking(m,c,x+eps*v,tasks,4000.,False)[0]-point_tracking(m,c,x-eps*v,tasks,4000.,False)[0])/(2*eps)
        np.testing.assert_allclose(j@v.ravel(),numeric,rtol=2e-6,atol=2e-6)
