"""A same-rate conversion must not lag small root rotations by one frame."""
import math,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scripts.export_cmu90_19_supermimic import selected_source,preserve_same_grid_poses
ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/upstream/csv_to_npz.py').is_file(), 'Local pinned converter snapshots are required for this integration control')
class IdentityGridTests(unittest.TestCase):
    def test_near_equal_rotations_preserve_frames_and_known_velocities(self):
        upstream=ROOT/'evaluation/diagnostics/cmu90_19_supermimic_contract_v1/upstream'
        namespace={'torch':torch,'np':np,'math':math}
        selected_source(upstream/'math.py',{'quat_slerp','quat_mul','quat_conjugate','axis_angle_from_quat'},namespace)
        selected_source(upstream/'csv_to_npz.py',{'MotionLoader'},namespace)
        t=np.arange(100)/50.;q=np.zeros((100,36));q[:,0]=.1*t;q[:,2]=.8
        q[:,3:7]=Rotation.from_rotvec(np.c_[np.zeros((100,2)),.05*t]).as_quat(scalar_first=True);q[:,7:]=.01*t[:,None]
        with tempfile.TemporaryDirectory(prefix='gmr_identity_') as temporary:
            assert Path(temporary).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())
            csv=Path(temporary)/'motion.csv';np.savetxt(csv,np.c_[q[:,:3],q[:,[4,5,6,3]],q[:,7:]],delimiter=',',fmt='%.17g')
            motion=namespace['MotionLoader'](str(csv),[f'joint{i}' for i in range(29)],50.,50.,'cpu')
            original=motion.motion_base_rots.numpy()
            old_error=np.degrees((Rotation.from_quat(q[:,3:7],scalar_first=True).inv()*Rotation.from_quat(original,scalar_first=True)).magnitude()).max()
            self.assertGreater(float(old_error),.01)
            preserve_same_grid_poses(motion,q)
            self.assertTrue(np.array_equal(motion.motion_base_rots.numpy(),q[:,3:7].astype(np.float32)))
            self.assertTrue(np.array_equal(motion.motion_dof_poss.numpy(),q[:,7:].astype(np.float32)))
            self.assertLess(float(torch.abs(motion.motion_base_ang_vels[:,2]-.05).max()),1e-4)
            self.assertLess(float(torch.abs(motion.motion_base_lin_vels[:,0]-.1).max()),1e-5)
            self.assertLess(float(torch.abs(motion.motion_dof_vels-.01).max()),1e-5)


if __name__=='__main__':unittest.main()
