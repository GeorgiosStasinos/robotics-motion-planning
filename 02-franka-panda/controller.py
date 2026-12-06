"""Independent translation/orientation PID and constrained time stepping."""
import numpy as np
from model import log_rotation, HOME


def step_world(backend,q,v,tau,dt=0.001):
    """Semi-implicit Euler, Pinocchio integrate on the primary backend.

    Saturate torque and velocity; project position onto joint limits and remove
    outward velocity at a bound. This is a numerical stop, not contact physics.
    """
    if not np.isfinite(dt) or dt<=0: raise ValueError('dt must be positive')
    q,v,tau=(np.asarray(a,dtype=float) for a in (q,v,tau))
    if any(a.shape!=(7,) or not np.all(np.isfinite(a)) for a in (q,v,tau)):
        raise ValueError('Expected finite seven-element joint vectors')
    tau=np.clip(tau,-backend.effort,backend.effort)
    v_next=np.clip(v+dt*backend.acceleration(q,v,tau),-backend.velocity,backend.velocity)
    proposed=backend.integrate(q,dt*v_next)
    q_next=np.clip(proposed,backend.lower,backend.upper)
    outward=((q_next<=backend.lower)&(v_next<0))|((q_next>=backend.upper)&(v_next>0))
    v_next[outward]=0
    if not np.all(np.isfinite(q_next)) or not np.all(np.isfinite(v_next)):
        raise FloatingPointError('Non-finite simulation state')
    return q_next,v_next


class TaskSpacePID:
    """Wrench in world-aligned axes at the end-effector origin.

    Jacobian rows are [linear; angular], matching Pinocchio's convention.
    Derivative feedback uses desired minus actual twist, an approximation to
    the derivative of the rotation log for small tracking errors.
    """
    def __init__(self,backend,q_ref=HOME):
        self.backend=backend; self.q_ref=np.array(q_ref,dtype=float)
        self.kp=np.array([300.,300.,300.,45.,45.,45.])
        self.ki=np.array([12.,12.,12.,2.,2.,2.])
        self.kd=np.array([65.,65.,65.,15.,15.,15.])
        self.integral_limit=np.array([.15,.15,.15,.3,.3,.3])
        self.integral=np.zeros(6)

    def command(self,q,v,p_des,R_des,twist_des,dt,kinematics=None):
        p,R,J,_=kinematics if kinematics is not None else self.backend.kinematics(q)
        error=np.r_[p_des-p,log_rotation(R_des@R.T)]
        rate=twist_des-J@v
        integral=np.clip(self.integral+dt*error,-self.integral_limit,self.integral_limit)
        wrench=self.kp*error+self.ki*integral+self.kd*rate
        # Orthogonal kinematic torque projection; not dynamically consistent.
        N=np.eye(7)-np.linalg.pinv(J,rcond=1e-5)@J
        posture=8.0*(self.q_ref-q)-3.0*v
        tau=self.backend.gravity(q)+J.T@wrench+N@posture
        saturated=np.abs(tau)>self.backend.effort
        if not saturated.any(): self.integral=integral
        return np.clip(tau,-self.backend.effort,self.backend.effort),error,saturated
