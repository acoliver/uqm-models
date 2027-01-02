"""Rig-indexed Talana neutral residual. Coordinates in mm, row vectors."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist

HERE=Path(__file__).resolve().parent


def frame(state,names):
    return Rotation.from_quat(state[list(names).index('c_head'),3:7]).as_matrix()


def apply(vertices_mm,state,names,path=HERE/'talana.npz'):
    """Add the local corrective to unbatched evaluated MHR LOD1 vertices."""
    out=np.array(vertices_mm,copy=True)
    with np.load(path) as a:
        if out.shape!=(int(a['count']),3) or out.dtype.kind!='f':
            raise ValueError('Expected native LOD1 floating point vertices, in mm')
        out[a['ids']]+=a['local_delta']@frame(state,names).T
    return out


def camera():
    rot=Rotation.from_euler('xyz',[8.5,-1.7,5.46],degrees=True).as_matrix()
    mat=rot.T*[4.39,-4.39,4.39]
    return np.vstack([mat,[722,433.5,0]-np.array([0,1624,121])@mat])


def landmarks(v,f):
    rows=[]; xy=[]; labels=[]; noise=[]
    def add(name,idx,target,sigma,weight=1.):
        row=np.zeros(len(v));row[idx]=weight
        rows.append(row);xy.append(target);labels.append(name);noise.append(sigma)
    def pair(name,i,left,right,sigma=.08):
        j=np.linalg.norm(v-v[i]*[-1,1,1],axis=1).argmin()
        add(name+'_L',j,left,sigma);add(name+'_R',i,right,sigma)
    # MHR's closed surface has large triangles across each ocular inset. Ray
    # intersect them to sample iris centres rather than moving a lid to a pupil.
    for sign,goal in [(-1,(575.5,447.5)),(1,(868.5,419.5))]:
        a,b,c=v[f].transpose(1,0,2)
        def cross(u,w): return u[:,0]*w[:,1]-u[:,1]*w[:,0]
        q=np.array([sign*32.2,1624.35,0])-a
        with np.errstate(divide='ignore',invalid='ignore'):
            det=cross(b-a,c-a);u=cross(q,c-a)/det;w=cross(b-a,q)/det
        bary=np.c_[1-u-w,u,w]
        hit=np.where((bary>=0).all(1))[0]
        t=hit[np.argmax((v[f[hit],2]*bary[hit]).sum(1))]
        add('iris_'+('L' if sign<0 else 'R'),f[t],goal,.003,bary[t])
    # Image order, not anatomical laterality. Dense lid margins and canthi.
    pair('inner',1130,(652,468),(795,453),.04)
    pair('outer',1457,(513,460),(932,424),.06)
    pair('upper',1674,(577,438),(865,407),.035)
    pair('upper_inner',1851,(609,442),(835,414))
    pair('upper_outer',1846,(544,442),(897,410))
    pair('lower',2517,(570,472),(874,444),.04)
    pair('lower_inner',1399,(613,469),(832,445))
    pair('lower_outer',1454,(546,470),(898,440))
    pair('brow_in',715,(626,390),(810,356),.16)
    pair('brow_arch',2132,(564,376),(875,336),.18)
    pair('brow_tail',1114,(493,369),(940,332),.18)
    def mid(name,y,z,target,sigma=.07):
        add(name,np.linalg.norm(v-[0,y,z],axis=1).argmin(),target,sigma)
    mid('bridge',1622,135,(723,464),.16)
    mid('tip',1590.7,155.7,(744,608),.035)
    mid('base',1579.6,141.4,(752,662),.05)
    pair('ala',848,(666,630),(824,617))
    pair('ala_base',1746,(681,649),(810,637))
    pair('nostril',651,(705,646),(785,636))
    mid('cupids_bow',1565.7,143.5,(760,711))
    mid('seam',1557.4,139.1,(765,754),.045)
    mid('lower_roll',1549.3,142,(768,798))
    mid('lip_base',1544.2,138.3,(769,825),.11)
    pair('corner',963,(641,744),(905,709),.04)
    pair('upper_lip',2046,(676,735),(850,708),.11)
    mid('chin',1526.4,137.8,(779,883),.12)
    mid('menton',1506.6,118.8,(783,945))
    pair('chin_sides',381,(705,928),(853,923),.10)
    pair('jaw_inner',365,(644,890),(917,878),.10)
    pair('jaw',882,(565,821),(980,809),.10)
    pair('angle',988,(526,764),(1013,741),.10)
    pair('cheek',989,(488,645),(1035,625),.12)
    pair('temple',2237,(444,518),(1031,472),.19)
    pair('ear',138,(437,644),(1071,577),.24)
    return np.array(rows),np.array(xy),np.array(labels),np.array(noise)


def ramp(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def solve(data):
    v,f=data['rest'],data['faces'];cam=camera()
    rows,xy,labels,sigma=landmarks(v,f)
    src=rows@v
    p=v@cam[:3]+cam[3]
    # Smooth multi-scale 3D kernel. Neck fade follows the underside of the jaw
    # so the chin remains mobile while the attachment stays at rest.
    x,y,z=v.T
    gate=ramp((y-1501)/9)*ramp((y-1500+np.clip(z-64,0,55)*.68)/39)*ramp((z+12)/70)
    r=cdist(v,src,'sqeuclidean')
    K=sum(w*np.exp(-r/(2*s*s)) for s,w in [(42,.55),(19,.39),(10,.027)])
    K*=gate[:,None]
    # Solve at actual barycentric points, including the two iris samples.
    A=rows@K+np.diag(sigma**2)
    uv=K@np.linalg.solve(A,xy-rows@p[:,:2])
    # Depth is unobserved: retain native planes, soften supraorbital/chin
    # projection and support the cheeks and lip roll with broad relief.
    def bump(cx,cy,cz,sx,sy,sz):
        return np.exp(-.5*(((abs(x)-cx)/sx)**2+((y-cy)/sy)**2+((z-cz)/sz)**2))
    relief=(-2.8*bump(32,1642,126,22,9,16)+2.3*bump(45,1598,111,19,19,19)
            -2.7*bump(0,1525,133,21,14,22)+1.4*bump(0,1550,142,19,5,9)
            -1.7*bump(0,1595,154,11,12,10))*gate
    delta=np.c_[uv,relief*4.39]@np.linalg.inv(cam[:3])
    norm=np.linalg.norm(delta,axis=1,keepdims=True)
    delta*=(1+(norm/23)**8)**(-1/8)
    fitted=v+delta
    local_delta=delta@Rotation.from_quat(data['head_state'][3:7]).as_matrix()
    return dict(**data,fitted=fitted,local_delta=local_delta,camera=cam,controls=rows,
                labels=labels,targets=xy,projected=fitted@cam[:3]+cam[3])


def report(a):
    v=a['rest'];f=a['faces'];b=a['fitted'];rows=a['controls'];cam=a['camera']
    uv=rows@a['projected'][:,:2]; goal=a['targets']
    err=np.linalg.norm(uv-goal,axis=1)
    pre=rows@(v@cam[:3]+cam[3])[:,:2]
    lines=['name,rest_x_mm,rest_y_mm,rest_z_mm,target_x,target_y,before_x,before_y,after_x,after_y,error_px']
    for label,values in zip(a['labels'],np.c_[rows@v,goal,pre,uv,err]):
        lines.append(label+','+','.join('%.3f'%x for x in values))
    Path('landmarks.csv').write_text('\n'.join(lines)+'\n')
    def tri(x):
        i,j,k=x[f].transpose(1,0,2)
        return np.cross(j-i,k-i),np.linalg.norm(j-i,axis=1)
    n,d=tri(v);m,e=tri(b)
    print(len(v),'vertices',len(f),'faces',len(uv),'anchors; rms px before/after',np.sqrt(np.mean(np.sum((pre-goal)**2,1))),np.sqrt(np.mean(err**2)))
    print('iris xy',uv[:2], 'max mm',np.max(np.linalg.norm(b-v,axis=1)), 'edge ratios',np.percentile(e/d,[0,100]),'flips',((n*m).sum(1)<0).sum())
    print('largest errors',[(str(a['labels'][k]),float(round(err[k],2))) for k in err.argsort()[-6:]])

if __name__=='__main__':
    import sys
    if '--measure' in sys.argv:
        data=dict(np.load('measure.npz'))
    else:
        import native
        data=native.head()
    a=solve(data);report(a);np.savez_compressed('talana.npz',**a)
