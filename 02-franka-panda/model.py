"""Mesh-free Panda coursework model and two numerical dynamics backends.

The URDF is authored here from the numerical dimensions, limits and simplified
inertias in the supplied 2024 assignment model. No original meshes are needed.
Pinocchio is the assignment backend; NumPy is an independent reference backend.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_URDF = ROOT / 'model' / 'panda_coursework.urdf'
HOME = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.6, 0.7])


def write_coursework_urdf(path=DEFAULT_URDF):
    """Generate a dynamics-only URDF from the course model's numeric parameters."""
    robot = ET.Element('robot', name='panda_coursework')
    masses = [3.06, 2.34, 2.36, 2.38, 2.43, 3.5, 1.47, 0.45]
    def link(name, mass, inertia):
        item = ET.SubElement(robot, 'link', name=name)
        body = ET.SubElement(item, 'inertial')
        ET.SubElement(body, 'origin', xyz='0 0 0', rpy='0 0 0')
        ET.SubElement(body, 'mass', value=str(mass))
        ET.SubElement(body, 'inertia', ixx=str(inertia), iyy=str(inertia),
                      izz=str(inertia), ixy='0', ixz='0', iyz='0')
    def joint(name, parent, child, xyz, rpy, limits=None):
        node = ET.SubElement(robot, 'joint', name=name,
                             type='revolute' if limits else 'fixed')
        ET.SubElement(node, 'parent', link=parent)
        ET.SubElement(node, 'child', link=child)
        ET.SubElement(node, 'origin', xyz=' '.join(map(str, xyz)), rpy=' '.join(map(str, rpy)))
        if limits:
            ET.SubElement(node, 'axis', xyz='0 0 1')
            ET.SubElement(node, 'limit', **dict(zip(('lower','upper','effort','velocity'), map(str, limits))))
            ET.SubElement(node, 'dynamics', damping='1.0', friction='0')
    for i, mass in enumerate(masses):
        link(f'panda_link{i}', mass, .3)
    a = 1.57079632679
    offsets = [(0,0,.333),(0,0,0),(0,-.316,0),(.0825,0,0),(-.0825,.384,0),(0,0,0),(.088,0,0)]
    rolls = [0,-a,a,a,-a,a,a]
    limits = [(-2.8973,2.8973,87,2.175),(-1.7628,1.7628,87,2.175),(-2.8973,2.8973,87,2.175),(-3.0718,-.0698,87,2.175),(-2.8973,2.8973,12,2.61),(-.0175,3.7525,12,2.61),(-2.8973,2.8973,12,2.61)]
    for i in range(7):
        joint(f'panda_joint{i+1}',f'panda_link{i}',f'panda_link{i+1}',offsets[i],(rolls[i],0,0),limits[i])
    for name,mass,inertia in [('panda_link8',1e-10,.3),('panda_ee',1e-10,1e-6),('panda_hand',.68,.1),('panda_leftfinger',.01,.1),('panda_rightfinger',.01,.1)]:
        link(name,mass,inertia)
    yaw = -.785398163397
    for name,parent,child,xyz,rpy in [
        ('panda_joint8','panda_link7','panda_link8',(0,0,.107),(0,0,0)),
        ('panda_ee_joint','panda_link8','panda_ee',(0,0,.103),(0,0,yaw)),
        ('panda_hand_joint','panda_link8','panda_hand',(0,0,0),(0,0,yaw)),
        ('panda_finger_joint1','panda_hand','panda_leftfinger',(0,0,.0584),(0,0,0)),
        ('panda_finger_joint2','panda_hand','panda_rightfinger',(0,0,.0584),(0,0,0))]:
        joint(name,parent,child,xyz,rpy)
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    ET.indent(robot, space='  ')
    ET.ElementTree(robot).write(path, encoding='utf-8', xml_declaration=True)


def cross(a,b):
    """Fast cross product for individual 3-vectors."""
    return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])


def skew(a):
    x,y,z = a
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def rotation(axis, angle):
    k = skew(axis)
    return np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*(k@k)


def rpy_matrix(rpy):
    return rotation([0,0,1],rpy[2]) @ rotation([0,1,0],rpy[1]) @ rotation([1,0,0],rpy[0])


def log_rotation(R):
    """SO(3) logarithm in world axes; robust also near 180 degrees."""
    angle = np.arccos(np.clip((np.trace(R)-1)*.5,-1,1))
    v = np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])*.5
    if angle < 1e-7:
        return v
    if np.pi-angle < 1e-5:
        _, vec = np.linalg.eigh((R+R.T)*.5)
        axis = vec[:,-1]
        if axis@v < 0: axis = -axis
        return angle*axis
    return angle/np.sin(angle)*v


def load_franka(urdf=DEFAULT_URDF):
    """Return the Pinocchio model, with the gripper fixed and panda_ee present."""
    import pinocchio as pin
    model = pin.buildModelFromUrdf(str(urdf))
    if model.nq != 7 or model.nv != 7 or not model.existFrame('panda_ee'):
        raise ValueError('Expected seven revolute joints and the panda_ee frame.')
    return model


class PinocchioBackend:
    def __init__(self, urdf=DEFAULT_URDF):
        import pinocchio as pin
        self.pin = pin
        self.model = load_franka(urdf)
        self.data = self.model.createData()
        self.frame = self.model.getFrameId('panda_ee')
        self.lower = self.model.lowerPositionLimit.copy()
        self.upper = self.model.upperPositionLimit.copy()
        self.velocity = self.model.velocityLimit.copy()
        self.effort = self.model.effortLimit.copy()
        self.damping = read_damping(urdf)
        self.joint_ids = [self.model.getJointId(f'panda_joint{i}') for i in range(1,8)]

    def kinematics(self, q):
        pin,m,d = self.pin,self.model,self.data
        pin.forwardKinematics(m,d,q)
        pin.updateFramePlacements(m,d)
        p = d.oMf[self.frame].translation.copy(); R = d.oMf[self.frame].rotation.copy()
        points = np.vstack([np.zeros(3),*[d.oMi[i].translation.copy() for i in self.joint_ids],p])
        J = pin.computeFrameJacobian(m,d,q,self.frame,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).copy()
        return p,R,J,points

    def gravity(self,q):
        return self.pin.computeGeneralizedGravity(self.model,self.data,q).copy()

    def acceleration(self,q,v,tau):
        return self.pin.aba(self.model,self.data,q,v,tau-self.damping*v).copy()

    def integrate(self,q,dq):
        return self.pin.integrate(self.model,q,dq)


def read_damping(urdf):
    joints = {j.attrib['name']:j for j in ET.parse(urdf).getroot().findall('joint')}
    return np.array([float(joints[f'panda_joint{i}'].find('dynamics').get('damping','0')) if joints[f'panda_joint{i}'].find('dynamics') is not None else 0 for i in range(1,8)])


class NumpyBackend:
    """Independent rigid-body reference, restricted to the supplied serial Panda.

    Mass matrix is assembled from body COM Jacobians. Bias forces use world-frame
    Newton–Euler inertial forces with zero joint acceleration, including gravity.
    Fixed bodies are retained; no contact or collision dynamics are simulated.
    """
    def __init__(self, urdf=DEFAULT_URDF):
        root = ET.parse(urdf).getroot()
        joints = {j.attrib['name']:j for j in root.findall('joint')}
        links = {l.attrib['name']:l for l in root.findall('link')}
        def vec(text): return np.fromstring(text,sep=' ')
        self.offsets=[]; self.rotations=[]; self.axes=[]; lim=[]
        for i in range(1,8):
            j=joints[f'panda_joint{i}']; o=j.find('origin')
            self.offsets.append(vec(o.get('xyz','0 0 0')))
            self.rotations.append(rpy_matrix(vec(o.get('rpy','0 0 0'))))
            self.axes.append(vec(j.find('axis').get('xyz')))
            lim.append([float(j.find('limit').get(k)) for k in ('lower','upper','effort','velocity')])
        self.lower,self.upper,self.effort,self.velocity=np.array(lim).T
        self.damping=read_damping(urdf)
        self.bodies=[]; self.ee_offset=None; self.ee_rotation=None
        # Transform fixed descendants into their last moving link frame.
        children={}
        for j in root.findall('joint'):
            children.setdefault(j.find('parent').get('link'),[]).append(j)
        def add_body(name,index,p,R):
            if name=='panda_ee': self.ee_offset=p.copy(); self.ee_rotation=R.copy()
            inertial=links[name].find('inertial')
            if inertial is not None:
                o=inertial.find('origin'); xyz=vec(o.get('xyz','0 0 0')) if o is not None else np.zeros(3)
                r=rpy_matrix(vec(o.get('rpy','0 0 0'))) if o is not None else np.eye(3)
                I=inertial.find('inertia').attrib
                xx,yy,zz,xy,xz,yz=[float(I[k]) for k in ('ixx','iyy','izz','ixy','ixz','iyz')]
                localI=np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
                Q=R@r
                self.bodies.append((index,float(inertial.find('mass').get('value')),p+R@xyz,Q@localI@Q.T))
            for j in children.get(name,[]):
                if j.get('type')!='fixed': continue
                o=j.find('origin'); xyz=vec(o.get('xyz','0 0 0')) if o is not None else np.zeros(3)
                r=rpy_matrix(vec(o.get('rpy','0 0 0'))) if o is not None else np.eye(3)
                add_body(j.find('child').get('link'),index,p+R@xyz,R@r)
        for i in range(7): add_body(f'panda_link{i+1}',i,np.zeros(3),np.eye(3))
        if self.ee_offset is None: raise ValueError('Missing panda_ee frame')
        # Merge fixed-body inertia at each moving link's composite COM.
        self.mass=[]; self.com=[]; self.inertia=[]
        for i in range(7):
            b=[x for x in self.bodies if x[0]==i]; mass=sum(x[1] for x in b)
            center=sum((x[1]*x[2] for x in b),np.zeros(3))/mass
            I=np.zeros((3,3))
            for _,m,p,J in b:
                r=p-center; I+=J+m*((r@r)*np.eye(3)-np.outer(r,r))
            self.mass.append(mass); self.com.append(center); self.inertia.append(I)
        self.mass=np.array(self.mass); self.com=np.array(self.com); self.inertia=np.array(self.inertia)
        self.mask=np.tril(np.ones((7,7),dtype=bool))
        self._q=None; self._v=None

    def _forward(self,q):
        if self._q is not None and np.array_equal(q,self._q): return self._fk
        p=np.zeros((7,3)); R=np.zeros((7,3,3)); z=np.zeros((7,3)); parentp=np.zeros(3); parentR=np.eye(3)
        for i in range(7):
            p[i]=parentp+parentR@self.offsets[i]
            pre=parentR@self.rotations[i]; z[i]=pre@self.axes[i]
            R[i]=pre@rotation(self.axes[i],q[i]); parentp=p[i]; parentR=R[i]
        self._q=np.copy(q); self._fk=(p,R,z)
        return self._fk

    def kinematics(self,q):
        p,R,z=self._forward(q)
        ee=p[-1]+R[-1]@self.ee_offset; orient=R[-1]@self.ee_rotation
        J=np.vstack((np.cross(z,ee-p).T,z.T))
        return ee,orient,J,np.vstack((np.zeros(3),p,ee))

    def _terms(self,q,v):
        p,R,z=self._forward(q)
        c=p+np.einsum('ijk,ik->ij',R,self.com)
        Jv=np.cross(z[None,:,:],c[:,None,:]-p[None,:,:])*self.mask[:,:,None]
        Jw=z[None,:,:]*self.mask[:,:,None]
        inertia=R@self.inertia@R.transpose(0,2,1)
        M=np.einsum('bji,bki,b->jk',Jv,Jv,self.mass)+np.einsum('bji,bil,bkl->jk',Jw,inertia,Jw)
        gravity=np.einsum('bji,bi->j',Jv,self.mass[:,None]*np.array([0.,0.,9.81]))
        omega=np.zeros(3); alpha=np.zeros(3); acc=np.array([0.,0.,9.81]); prev=np.zeros(3)
        forces=np.zeros((7,3)); moments=np.zeros((7,3))
        for i in range(7):
            delta=p[i]-prev
            acc=acc+cross(alpha,delta)+cross(omega,cross(omega,delta))
            alpha=alpha+cross(omega,z[i]*v[i]); omega=omega+z[i]*v[i]
            r=c[i]-p[i]
            forces[i]=self.mass[i]*(acc+cross(alpha,r)+cross(omega,cross(omega,r)))
            moments[i]=inertia[i]@alpha+cross(omega,inertia[i]@omega)
            prev=p[i]
        bias=np.einsum('bji,bi->j',Jv,forces)+np.einsum('bji,bi->j',Jw,moments)
        return M,bias,gravity

    def gravity(self,q):
        p,R,z=self._forward(q); c=p+np.einsum('ijk,ik->ij',R,self.com)
        Jv=np.cross(z[None,:,:],c[:,None,:]-p[None,:,:])*self.mask[:,:,None]
        return np.einsum('bji,bi->j',Jv,self.mass[:,None]*np.array([0.,0.,9.81]))

    def acceleration(self,q,v,tau):
        M,bias,_=self._terms(q,v)
        return np.linalg.solve(M,tau-self.damping*v-bias)

    def integrate(self,q,dq):
        return q+dq  # all seven joints are bounded revolute coordinates


if __name__=='__main__':
    write_coursework_urdf()
