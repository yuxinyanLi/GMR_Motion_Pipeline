import unittest
import mujoco
import numpy as np
from motion_pipeline.plane_geometry import PlaneGeometry


class FlatFootCorners(unittest.TestCase):
    def test_tied_flat_corners_capture_rotation_that_face_center_misses(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom type="plane" size="1 1 .1"/>
          <body pos="0 0 .02"><freejoint/><geom type="box" size=".1 .05 .02"/></body>
        </worldbody></mujoco>''')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        plane=PlaneGeometry(model);g=1;points=plane.near_floor_points(data,g)
        self.assertEqual(len(points),4)
        perturb=np.zeros(model.nv);perturb[3]=1e-3
        jp=np.zeros((3,model.nv));height,point=plane.lowest(data,g)
        mujoco.mj_jac(model,data,jp,None,point,1)
        center_prediction=height+jp[2]@perturb
        corner_predictions=[]
        for point in points:
            mujoco.mj_jac(model,data,jp,None,point,1)
            corner_predictions.append(point[2]+jp[2]@perturb)
        mujoco.mj_integratePos(model,data.qpos,perturb,1.)
        mujoco.mj_forward(model,data);actual=plane.lowest(data,g)[0]
        self.assertAlmostEqual(center_prediction,0.)
        self.assertLess(actual,-4e-5)
        self.assertAlmostEqual(min(corner_predictions),actual,delta=2e-8)


if __name__=='__main__':unittest.main()
