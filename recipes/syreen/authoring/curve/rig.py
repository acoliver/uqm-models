import sys
sys.path[:0]=['../harbor','../covefit']
from harbor import *
import harbor as m
base=dict(np.load('../covefit/strand-rig.npz'))
p[:]=base['params'];start=p.copy()
m.free=free=r.free[(r.free>=7)&(r.free<50)]
# Incremental world-axis rotations at moving joint origins. Each branch
# includes the pivot frame, including procedural twist descendants.
spec=[('c_spine2','zy'),('c_spine3','yxz'),('r_clavicle','zy'),('r_uparm','z'),('l_clavicle','zy'),('c_neck','zx'),('c_head','zx'),('r_lowarm','y'),('l_wrist','xyz'),('r_wrist','xyz'),('l_lowarm','xyz'),('r_uparm','xy')]
branches=[]
for name,axes in spec:
    k=ids[name];mask=np.arange(len(parents))==k
    for i in range(1,len(mask)):mask[i]|=mask[parents[i]]
    branches.append((k,mask,axes))
cap=np.radians([7,7,10,10,9,18,10,16,12,12,19,14,18,14,14]+[15]*11)
lo=np.r_[r.lo[free],-cap];hi=np.r_[r.hi[free],cap]
seed=np.r_[p[free],cap*0]
original=m.rotate
def apply(state,angle,extra):
    out=original(state,angle,extra)
    col=0
    for k,mask,axes in branches:
        for axis in axes:
            h=torch.as_tensor(turns[:,col,None]/2,dtype=state.dtype); col+=1
            if not h.any():continue
            unit=torch.eye(3,dtype=h.dtype)['xyz'.index(axis)]
            u=(h.sin()*unit)[:,None,:];w=h.cos()[:,:,None]
            a=out[:,mask];o=out[:,k:k+1,:3].clone();v=a[:,:,:3]-o
            cross=torch.linalg.cross
            a[:,:,:3]=o+v+2*cross(u,cross(u,v)+w*v)
            q=a[:,:,3:6].clone();s=a[:,:,6:7].clone()
            a[:,:,3:6]=w*q+s*u+cross(u,q);a[:,:,6:7]=w*s-(u*q).sum(-1,keepdim=True)
            out[:,mask]=a
    return out
m.rotate=apply
def unpack(u):
    global turns
    turns=u[:,len(free):]
    return batch(u[:,:len(free)])
def pose(u):
    z,t=evaluate(unpack(u[None])[0],deg,scap)
    z.update(lilt_rad=turns[0],lilt_axes=np.array([n+':'+a for n,axes in spec for a in axes]),lilt_state=t)
    return z,t
assert np.array_equal(pose(seed)[0]['v'],base['v'])
base=dict(np.load('../dune/coast-rig.npz'))
p[:]=base["params"]
seed=np.r_[base['params'][free],base['lilt_rad']]
np.testing.assert_array_equal(pose(seed)[0]['v'],base['v'])
faces=F[ft=='torso']
edges=np.unique(np.sort(np.vstack([faces[:,[i,i-1]] for i in range(3)]),axis=1),axis=0)
xs=np.linspace(250,435,20)
slopes=np.tan(np.radians([-10,6,0]))
def contour(v):
    a,b=edges.T
    out=[]
    for x0 in xs:
        e=edges[(v[a,0]<=x0)!=(v[b,0]<=x0)]
        h=sample(v[e],x0)
        out.append(e[h.argmin(0)])
    return np.array(out)
def sample(points,x0):
    a,b=np.moveaxis(points,-2,0);d=b-a
    q=a+d*((x0-a[...,0])/d[...,0])[...,None]
    if np.ndim(x0)==0:return q[:,1,None]+q[:,2,None]*slopes
    return q[...,1]+q[...,2]*slopes
