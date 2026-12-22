import unittest
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from motion_pipeline.plane_geometry import PlaneGeometry,nonredundant_floor_points
from motion_pipeline.mesh_separation import MeshSeparation


class GeometryKernelEquivalence(unittest.TestCase):
    def test_mesh_height_matches_all_vertices(self):
        from itertools import product
        rng=np.random.default_rng(44);vertices=np.vstack([np.array(list(product([-.1,.1],repeat=3))),rng.uniform(-.09,.09,(200,3))])
        text=' '.join(map(str,vertices.ravel()))
        model=mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="box" vertex="{text}"/></asset><worldbody><body><freejoint/><geom type="mesh" mesh="box"/></body></worldbody></mujoco>')
        data=mujoco.MjData(model);plane=PlaneGeometry(model)
        for rot in Rotation.random(50,random_state=rng):
            data.qpos[3:7]=rot.as_quat(scalar_first=True);mujoco.mj_forward(model,data)
            expected=data.geom_xpos[0,2]+np.min(plane.vertices[0]@data.geom_xmat[0].reshape(3,3)[2])
            self.assertAlmostEqual(plane.lowest(data,0)[0],expected,places=11)
        self.assertLess(len(plane.support_vertices[0]),len(plane.vertices[0]))

    def test_pruned_rows_follow_from_lowest_row_over_entire_trust_box(self):
        rng=np.random.default_rng(77);lowest=np.array([0.,0.,.001]);points=np.c_[rng.uniform(-.2,.2,(500,2)),rng.uniform(.001,.03,500)]
        rotation_map=np.c_[np.zeros((3,3)),np.eye(3)]
        kept=nonredundant_floor_points(points,lowest,rotation_map,.01)
        removed=[p for p in points if not np.any(np.all(np.isclose(kept,p,atol=1e-14,rtol=0),axis=1))]
        self.assertGreater(len(removed),100)
        for p in removed:
            grad=np.array([0.,0.,1.,p[1],-p[0],0.]);step=-.01*np.sign(grad);step[2]=-.001
            self.assertGreaterEqual(p[2]+grad@step,-1e-10)
        flat=np.array([[.2,0.,.001],[-.2,0.,.001]])
        self.assertEqual(len(nonredundant_floor_points(flat,lowest,rotation_map,.01)),3)

    def test_aabb_pruning_preserves_distance_and_jacobians(self):
        model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="box" size=".12 .08 .06"/></body><body><freejoint/><geom type="capsule" size=".06 .15"/></body><body pos="1 1 1"><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
        data=mujoco.MjData(model);fast=MeshSeparation(model);slow=MeshSeparation(model,use_aabb=False);rng=np.random.default_rng(78)
        for _ in range(40):
            data.qpos[:3]=[0,0,.5];data.qpos[7:10]=rng.uniform([-.4,-.4,.2],[.4,.4,.8]);data.qpos[3:7]=Rotation.random(random_state=rng).as_quat(scalar_first=True);data.qpos[10:14]=Rotation.random(random_state=rng).as_quat(scalar_first=True)
            mujoco.mj_forward(model,data);a=fast.query(data,np.arange(model.nv),True);b=slow.query(data,np.arange(model.nv),True)
            np.testing.assert_allclose(a[0],b[0],atol=1e-12);np.testing.assert_allclose(a[1],b[1],atol=1e-12)
            self.assertEqual(a[2:],b[2:])
