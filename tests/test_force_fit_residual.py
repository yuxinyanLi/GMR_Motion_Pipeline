"""Controls with known required contact: static support and ballistic flight."""
import unittest
import numpy as np
import mujoco
from types import SimpleNamespace
from unittest.mock import patch
from motion_pipeline.trajectory_coordinates import TrajectoryCoordinates
from motion_pipeline.force_fit_residual import ForceFitResidual
from motion_pipeline.force_fit_derivatives import FastForceFitResidual
from scripts.optimize_training_force_fit_fast import power_residual


class ForceFitTests(unittest.TestCase):
    def setup_fitter(self,height):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <geom type="plane" size="1 1 .1" condim="3"/>
        <body><freejoint/><geom type="sphere" size=".1" mass="2"/></body>
        </worldbody></mujoco>''')
        q=np.tile(model.qpos0,(3,1));q[:,2]=height
        coordinates=TrajectoryCoordinates(model,q,np.array([],dtype=int),'free')
        return ForceFitResidual(model,coordinates,.02,[1],weight=1.),coordinates

    def test_static_near_floor_has_support_but_floating_static_does_not(self):
        grounded,c=self.setup_fitter(.103)
        self.assertLess(grounded.evaluate(c.initial,False)[0][0],1e-5)
        floating,c=self.setup_fitter(2.)
        self.assertAlmostEqual(floating.evaluate(c.initial,False)[0][0],1.,places=6)

    def test_ballistic_flight_and_envelope_derivative(self):
        fitter,c=self.setup_fitter(2.);x=c.initial.copy()
        r,J,_=fitter.evaluate(x,True);eps=1e-6;xp=x.copy();xm=x.copy()
        xp[1,2]+=eps;xm[1,2]-=eps
        numeric=(fitter.evaluate(xp,False)[0]-fitter.evaluate(xm,False)[0])/(2*eps)
        self.assertLess(float(np.abs(numeric-J[:,8].toarray().ravel()).max()),1e-4)
        x[:,2]=2.-.5*9.81*(np.arange(3)*.02)**2
        self.assertLess(fitter.evaluate(x,False)[0][0],1e-6)

    def test_inverse_fd_matches_direct_derivative_with_an_actuated_link(self):
        model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body pos="0 0 2"><freejoint/><geom size=".1" mass="2"/>
        <body pos=".2 0 0"><joint name="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03" mass="1"/>
        </body></body></worldbody><actuator><motor joint="hinge" forcerange="-4 4"/></actuator></mujoco>''')
        q=np.tile(model.qpos0,(3,1));q[:,7]=[.1,.12,.13]
        c=TrajectoryCoordinates(model,q,[0],'free')
        direct=ForceFitResidual(model,c,.02,[1],weight=1.)
        fast=FastForceFitResidual(model,c,.02,[1],weight=1.)
        r,J,_=direct.evaluate(c.initial,True);fr,fJ,_=fast.evaluate(c.initial,True)
        self.assertLess(float(np.abs(r-fr).max()),1e-9)
        self.assertLess(float(np.abs((J-fJ).toarray()).max()),.002)

    def test_stalled_qp_uses_a_feasible_friction_cone_projection(self):
        fitter,c=self.setup_fitter(.103)
        poses=np.stack([c.pose(i,x) for i,x in enumerate(c.initial)])
        with patch('motion_pipeline.force_fit_residual.osqp.OSQP') as ctor:
            ctor.return_value.solve.return_value=SimpleNamespace(info=SimpleNamespace(status_val=7,prim_res=1.))
            residual,points,forces=fitter.project(poses,1)
        self.assertLess(float(np.abs(residual).max()),1e-6)
        self.assertEqual(fitter.diagnostics['bounded_lsq_fallbacks'],1)
        self.assertAlmostEqual(float(forces[:,2].sum()),fitter.bw,places=6)
        for (_,_,mu),force in zip(points,forces):
            self.assertGreaterEqual(float(force[2]),0.)
            self.assertLessEqual(float(abs(force[0])+abs(force[1])),float(mu*force[2])+1e-8)

    def test_peak_cost_derivative_matches_physical_projection_difference(self):
        fitter,c=self.setup_fitter(2.);x=c.initial.copy();r,J,_=fitter.evaluate(x,True)
        transformed,tJ=power_residual(r,J,1.,2.)
        eps=1e-6;xp=x.copy();xm=x.copy();xp[1,2]+=eps;xm[1,2]-=eps
        rp=power_residual(fitter.evaluate(xp,False)[0],None,1.,2.)[0]
        rm=power_residual(fitter.evaluate(xm,False)[0],None,1.,2.)[0]
        self.assertLess(float(np.abs((rp-rm)/(2*eps)-tJ[:,8].toarray().ravel()).max()),1e-3)


if __name__=='__main__':unittest.main()
