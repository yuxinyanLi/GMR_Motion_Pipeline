"""Scalar trajectory variables with optional free-base relative SO(3) offsets."""
import numpy as np
from scipy.spatial.transform import Rotation,Slerp


def right_jacobian(v):
    angle=np.linalg.norm(v);x,y,z=v;K=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    if angle<1e-7:return np.eye(3)-.5*K+K@K/6
    return np.eye(3)-(1-np.cos(angle))/angle**2*K+(angle-np.sin(angle))/angle**3*(K@K)


class TrajectoryCoordinates:
    def __init__(self,model,poses,selected_joint_indices,root_policy,analytic_slerp=False):
        self.model=model;self.base=np.asarray(poses,dtype=np.float64).copy();self.joints=np.array(selected_joint_indices,dtype=int);self.policy=root_policy
        self.analytic_slerp=analytic_slerp
        self.rotations=Rotation.from_quat(poses[:,3:7],scalar_first=True)
        self.prefix=6 if root_policy=='free' else 3 if root_policy=='xyz' else 1 if root_policy=='z' else 0
        self.dimension=self.prefix+len(self.joints)
        self.initial=np.c_[np.zeros((len(poses),self.prefix)),poses[:,self.joints+7]]
        if root_policy=='z':self.initial[:,0]=poses[:,2]
        if root_policy=='free':self.initial[:,:3]=poses[:,:3]
        if root_policy=='xyz':self.initial[:,:3]=poses[:,:3]

    def pose(self,i,x):
        p=self.base[i].copy();p[self.joints+7]=x[self.prefix:]
        if self.policy=='z':p[2]=x[0]
        if self.policy=='xyz':p[:3]=x[:3]
        if self.policy=='free':
            p[:3]=x[:3];p[3:7]=(self.rotations[i]*Rotation.from_rotvec(x[3:6])).as_quat(scalar_first=True)
        return p

    def velocity_map(self,i,x):
        S=np.zeros((self.model.nv,self.dimension));S[6+self.joints,self.prefix+np.arange(len(self.joints))]=1
        if self.policy=='z':S[2,0]=1
        if self.policy=='xyz':S[:3,:3]=np.eye(3)
        if self.policy=='free':S[:3,:3]=np.eye(3);S[3:6,3:6]=right_jacobian(x[3:6])
        return S

    def interpolate(self,i,fraction,x,jacobian=True):
        p0=self.pose(i,x[i]);p1=self.pose(i+1,x[i+1]);p=(1-fraction)*p0+fraction*p1
        def interp(a,b):return Slerp([0.,1.],Rotation.from_quat([a,b],scalar_first=True))(fraction)
        rotation=interp(p0[3:7],p1[3:7]);p[3:7]=rotation.as_quat(scalar_first=True)
        if not jacobian:return p,None,None
        A=(1-fraction)*self.velocity_map(i,x[i]);B=fraction*self.velocity_map(i+1,x[i+1])
        if self.policy=='free':
            if self.analytic_slerp:
                r0=Rotation.from_quat(p0[3:7],scalar_first=True);r1=Rotation.from_quat(p1[3:7],scalar_first=True)
                relative=r0.inv()*r1;phi=relative.as_rotvec()
                H=fraction*right_jacobian(fraction*phi)@np.linalg.inv(right_jacobian(phi))
                A[3:6,3:6]=(Rotation.from_rotvec(-fraction*phi).as_matrix()-H@relative.as_matrix().T)@right_jacobian(x[i,3:6])
                B[3:6,3:6]=H@right_jacobian(x[i+1,3:6])
                return p,A,B
            # Numerical derivative only for the six SLERP angular columns. Task,
            # scalar-coordinate and point geometry Jacobians remain analytic.
            eps=1e-6
            for endpoint,T in [(i,A),(i+1,B)]:
                for j in range(3,6):
                    plus=x[endpoint].copy();minus=plus.copy();plus[j]+=eps;minus[j]-=eps
                    qp=self.pose(endpoint,plus)[3:7];qm=self.pose(endpoint,minus)[3:7]
                    rp=interp(qp,p1[3:7]) if endpoint==i else interp(p0[3:7],qp)
                    rm=interp(qm,p1[3:7]) if endpoint==i else interp(p0[3:7],qm)
                    T[3:6,j]=((rotation.inv()*rp).as_rotvec()-(rotation.inv()*rm).as_rotvec())/(2*eps)
        return p,A,B
