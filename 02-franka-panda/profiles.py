"""Four smooth, small-amplitude Cartesian pose profiles."""
import numpy as np
from model import rotation

NAMES=('translation','circle','orientation','combined')
MOVE_TIME=4.0
HOLD_TIME=2.0
DT=0.001


def desired_pose(name,t,p0,R0,move_time=MOVE_TIME):
    u=np.clip(t/move_time,0,1)
    s=10*u**3-15*u**4+6*u**5
    ds=(30*u**2-60*u**3+30*u**4)/move_time
    delta=np.zeros(3); speed=np.zeros(3); axis=np.array([0.,0.,1.]); angle=omega=0.
    if name=='translation':
        d=np.array([-.06,.06,.05]); delta=d*s; speed=d*ds
    elif name=='circle':
        a=2*np.pi*s; da=2*np.pi*ds; r=.045
        delta=r*np.array([0,np.sin(a),1-np.cos(a)])
        speed=r*da*np.array([0,np.cos(a),np.sin(a)])
    elif name=='orientation':
        axis=np.array([0.,1.,0.]); angle=.35*s; omega=.35*ds
    elif name=='combined':
        d=np.array([-.055,-.055,.035]); delta=d*s; speed=d*ds
        axis=np.array([1.,0.,1.])/np.sqrt(2); angle=-.30*s; omega=-.30*ds
    else: raise ValueError(f'Unknown profile: {name}')
    return p0+delta,rotation(axis,angle)@R0,np.r_[speed,axis*omega]
