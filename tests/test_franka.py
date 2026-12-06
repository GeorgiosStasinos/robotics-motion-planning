"""Deterministic checks for the reconstruction; optional Pinocchio cross-check."""
from pathlib import Path
import sys
import tempfile
import unittest
import importlib.util
import numpy as np

HW2=Path(__file__).resolve().parents[1]/'02-franka-panda'
sys.path.insert(0,str(HW2))
from model import HOME, DEFAULT_URDF, NumpyBackend, PinocchioBackend, rotation, log_rotation, write_coursework_urdf
from controller import TaskSpacePID, step_world
from profiles import NAMES, desired_pose


class FrankaTests(unittest.TestCase):
    def setUp(self):
        self.robot=NumpyBackend(); self.q=HOME.copy(); self.v=np.array([.15,-.12,.08,.2,-.11,.07,.1])

    def test_jacobian_matches_finite_difference(self):
        p,R,J,_=self.robot.kinematics(self.q); eps=1e-6
        for i in range(7):
            dq=np.zeros(7); dq[i]=eps
            pp,Rp,_,_=self.robot.kinematics(self.q+dq)
            pm,Rm,_,_=self.robot.kinematics(self.q-dq)
            np.testing.assert_allclose(J[:3,i],(pp-pm)/(2*eps),atol=1e-7)
            np.testing.assert_allclose(J[3:,i],log_rotation(Rp@Rm.T)/(2*eps),atol=1e-7)

    def test_mass_and_gravity(self):
        M,b,g=self.robot._terms(self.q,np.zeros(7))
        np.testing.assert_allclose(M,M.T,atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(M).min(),0)
        np.testing.assert_allclose(b,g,atol=1e-11)
        np.testing.assert_allclose(self.robot.acceleration(self.q,np.zeros(7),g),0,atol=1e-11)
        # Gravity must equal the gradient of potential energy.
        def potential(q):
            p,R,_=self.robot._forward(q)
            return 9.81*np.dot(self.robot.mass,(p+np.einsum('ijk,ik->ij',R,self.robot.com))[:,2])
        eps=1e-6; numeric=[]
        for i in range(7):
            dq=np.eye(7)[i]*eps; numeric.append((potential(self.q+dq)-potential(self.q-dq))/(2*eps))
        np.testing.assert_allclose(g,numeric,atol=1e-7)

    def test_coriolis_energy_identity(self):
        M,b,g=self.robot._terms(self.q,self.v); eps=1e-5
        Mp,_,_=self.robot._terms(self.q+eps*self.v,self.v)
        Mm,_,_=self.robot._terms(self.q-eps*self.v,self.v)
        self.assertAlmostEqual(float(self.v@(b-g)),float(.5*self.v@((Mp-Mm)/(2*eps))@self.v),places=7)

    def test_step_enforces_bounds(self):
        r=self.robot; q=r.upper.copy(); v=r.velocity.copy()
        qn,vn=step_world(r,q,v,100*r.effort)
        self.assertTrue(np.all(qn<=r.upper) and np.all(qn>=r.lower))
        self.assertTrue(np.all(abs(vn)<=r.velocity))
        self.assertTrue(np.all(vn[qn>=r.upper]<=0))
        with self.assertRaises(ValueError): step_world(r,q,v,np.zeros(7),dt=0)

    def test_pose_profiles(self):
        p,R,J,_=self.robot.kinematics(self.q)
        for name in NAMES:
            pd,Rd,twist=desired_pose(name,0,p,R)
            np.testing.assert_allclose(pd,p); np.testing.assert_allclose(Rd,R); np.testing.assert_allclose(twist,0)
            pd,Rd,twist=desired_pose(name,2.1,p,R)
            np.testing.assert_allclose(Rd@Rd.T,np.eye(3),atol=1e-12)
            pp,Rp,_=desired_pose(name,2.1+1e-5,p,R); pm,Rm,_=desired_pose(name,2.1-1e-5,p,R)
            np.testing.assert_allclose(twist[:3],(pp-pm)/2e-5,atol=1e-7)
            np.testing.assert_allclose(twist[3:],log_rotation(Rp@Rm.T)/2e-5,atol=1e-7)

    def test_nullspace_and_initial_hold(self):
        p,R,J,_=self.robot.kinematics(self.q)
        N=np.eye(7)-np.linalg.pinv(J,rcond=1e-5)@J
        np.testing.assert_allclose(J@N,0,atol=1e-10)
        tau,e,sat=TaskSpacePID(self.robot,self.q).command(self.q,np.zeros(7),p,R,np.zeros(6),.001)
        np.testing.assert_allclose(e,0,atol=1e-12)
        np.testing.assert_allclose(tau,self.robot.gravity(self.q),atol=1e-12)
        self.assertFalse(sat.any())

    def test_generated_urdf_reproducibility(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.urdf'; write_coursework_urdf(path)
            self.assertEqual(path.read_bytes(),DEFAULT_URDF.read_bytes())

    @unittest.skipUnless(importlib.util.find_spec('pinocchio'),'Pinocchio not installed')
    def test_pinocchio_reference_agreement(self):
        a=PinocchioBackend(); b=self.robot
        for q in (self.q,self.q+np.array([.05,-.03,.1,.05,-.05,.05,-.08])):
            for x,y in zip(a.kinematics(q)[:3],b.kinematics(q)[:3]): np.testing.assert_allclose(x,y,atol=1e-8)
            np.testing.assert_allclose(a.gravity(q),b.gravity(q),atol=1e-7)
            tau=b.gravity(q)+np.array([1.,-.3,.2,-.1,.3,-.4,.2])
            np.testing.assert_allclose(a.acceleration(q,self.v,tau),b.acceleration(q,self.v,tau),atol=1e-7)
            qn,vn=step_world(a,q,self.v,tau); qr,vr=step_world(b,q,self.v,tau)
            np.testing.assert_allclose(qn,qr,atol=1e-9); np.testing.assert_allclose(vn,vr,atol=1e-9)


if __name__=='__main__': unittest.main()
