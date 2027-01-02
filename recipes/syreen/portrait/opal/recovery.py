"""Private seated portrait. Daybreakfit world millimetres, Port bind-space shading."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import cv2 as cv
from numba import njit
from opal.skin import skin_render as s
from opal.cascade.hair import _catmull_rom
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

P=Path(__file__).resolve().parent

def face_coordinates(a):
    h=s.still.head(); ref=a['rest'].copy().astype(float)
    ref[h['ids']]=h['rest']
    return ref

def camera(yaw):
    rot=Rotation.from_euler('y',yaw,degrees=True).as_matrix()*[3.35,-3.35,1]
    return np.vstack([rot,np.array([600.,580.,0])-np.array([475,224,113])@rot])

@lru_cache(None)
def locks():
    a=s.model(); ids=s.still.head()['ids'];ids=ids[a['v'][ids,1]>=310]
    tree=cKDTree(a['v'][ids]);rng=np.random.default_rng(974)
    pts=[];roots=[];dye=[];shade=[]
    def lock(ctrl,n,width,orange=False):
        guide=_catmull_rom(np.array(ctrl,float),86)
        u=np.linspace(0,1,len(guide))[None,:,None]
        target=guide[0]+rng.normal(size=(n,3))*[7,4,10]
        ind=ids[tree.query(target)[1]]
        offsets=rng.normal(size=(n,1,3)).clip(-2.6,2.6)*width
        phase=rng.uniform(0,6.28,(n,1,3));curl=np.sin(16*u+phase)+.45*np.sin(37*u+phase)
        curve=guide+offsets*(.62+.42*np.sin(3.6*u))+curl*(.22*width+.35)
        curve+=(a['v'][ind,None]-curve[:,:1])*np.exp(-u*26)
        # Offset the ends along the lock instead of ending every fiber at a cap.
        curve+=s.unit(np.gradient(guide,axis=0))*rng.normal(size=(n,1,1))*u**4*11
        pts.append(curve.astype('f'));roots.append(ind);dye.extend([orange]*n)
        shade.extend(np.clip(rng.lognormal(-.04,.24,n),.52,2))
    for side in [-1,1]:
        for j in range(14):
            t=j/13;f=side;z=165-165*t;h=9*np.sin(j*1.18);x=477+f*3
            y=329+30*np.sin(t*2.7)
            wave=[(x,y,z),(x+f*17,354+24*np.sin(t*3)+h,z+14),
                  (x+f*53,368+h+10*np.sin(t*4)+6*f,z+9),(x+f*83,345+h,z-7),
                  (x+f*91,312+h,z-17),(x+f*(88-5*np.sin(j)),267+h,z-26),
                  (x+f*98,228+h,z-44),(x+f*91,188+h,z-62)]
            if side<0:
                wave.extend([(342+h,164+h,z-99),(298,171+h-25*t,z-149),(250,149+h-27*t,z-172),(196,126+h-25*t,z-167),(153,132+h-30*t,z-157),(99,104+h-30*t,z-185),(45,97+h-41*t,z-163),(-16,62+h-25*t,z-148),(-91,48+h-57*t,z-128)])
            else:
                wave.extend([(583+h,148+h,z-96),(585,109+h,z-144),(550+h,67,z-163),(510,50,z-160),(455,8+h,z-169)])
            lock(wave,850,6.0)
        for j in range(5):
            w=side;z=157-j*10;k=j*4
            lock([(479+52*w,320+k,z),(479+69*w,315+k,z+8),(479+81*w,284+k,z),(479+78*w,248+k,z-16),(479+88*w,208+k,z-36),(479+72*w,164+k,z-56),(479+86*w,120+k,z-97),(479+63*w,76+k,z-130)],620,5)
    lock([(445,335,162),(425,349,185),(398,331,183),(393,295,166),(391,271,158),(404,241,162),(394,214,167),(374,191,164),(363,159,142),(340,140,132)],690,2.45,True)
    return dict(points=np.concatenate(pts),scalp_ids=np.concatenate(roots),orange=np.array(dye),shade=np.array(shade,'f'))

@njit(cache=True)
def fibers(img,z,p,c):
    for i in range(len(p)):
        for j in range(1,p.shape[1]):
            x,y,d=p[i,j-1];dx,dy,dz=p[i,j]-p[i,j-1]
            if min(x,x+dx)>=img.shape[1] or max(x,x+dx)<0 or min(y,y+dy)>=img.shape[0] or max(y,y+dy)<0:continue
            steps=1+int(1.4*max(abs(dx),abs(dy)))
            for k in range(steps):
                t=k/steps;u=int(x+dx*t);v=int(y+dy*t);w=d+dz*t
                if 0<=u<img.shape[1] and 0<=v<img.shape[0] and w>z[v,u]:
                    z[v,u]=w
                    for a in range(3):img[v,u,a]=c[i,j-1,a]+t*(c[i,j,a]-c[i,j-1,a])

def groom(img,z,cam):
    hair=locks();view=cam[:3,2];key=s.unit(np.array([-.63,.75,.38])+view)
    for sl in np.array_split(np.arange(len(hair['points'])),36):
        q=hair['points'][sl];p=q@cam[:3]+cam[3];t=s.unit(np.gradient(q,axis=1))
        gleam=np.exp(-((t@key-.06)/.18)**2)
        edge=np.clip((428-q[:,:,0])/90,0,1)*np.exp(-((t@np.array([-.74,.56,-.19]))/.27)**2)
        colors=np.array([12,11,16])+gleam[:,:,None]*[29,28,31]+edge[:,:,None]*[78,46,21]
        colors[hair['orange'][sl]]=np.array([136,56,21])+gleam[hair['orange'][sl],:,None]*[79,48,23]
        fibers(img,z,p,(colors*hair['shade'][sl,None,None]).clip(0,255).astype('f'))

@lru_cache(None)
def prepare():
    a=s.model();v,f,lab,attr=s.still.prepare(a,[],False)
    return v,f,lab,attr,face_coordinates(a)

def portrait(yaw):
    v,f,lab,attr,bind=prepare();cam=camera(yaw);w,h=1200,1200
    z,idx,bary=s.raster(v@cam[:3]+cam[3],f,w,h)
    yy,xx=np.mgrid[:h,:w];im=s.still.backdrop(xx/w,yy/h).astype('f');clay=im.copy()
    for top in range(0,h,48):
        rows=slice(top,top+48);mask=idx[rows]>=0;tri=idx[rows][mask]
        if not len(tri):continue
        def interp(a):return np.einsum('ij,ijk->ik',bary[rows][mask],a[f[tri]])
        at=interp(attr);n=s.unit(at[:,:3]);xyz=interp(bind)
        col=s.still.shade(at,lab[tri],cam[:3,2]);boost=s.daylight.apply(xyz,n,yaw,at[:,11],col,s.daylight.Light(.7,.49,.35))
        im[rows][mask]=boost
        clay[rows][mask]=(52+144*np.maximum(n@s.unit(np.array([-.42,.72,.59])),0)+32*np.maximum(n@cam[:3,2],0))[:,None]*at[:,3:4]**.6*[1,.98,.95]
    groom(im,z,cam)
    return [cv.resize(np.clip(a,0,255).astype('uint8'),(540,540),interpolation=cv.INTER_AREA) for a in (im,clay)]

if __name__=='__main__':
    out=P/sys.argv[1];out.mkdir();atlas=s.portrait_texture();s.still.portrait_texture=lambda:atlas
    views=[]
    for angle in (0,35,70):
        print(angle);views.append(np.vstack(portrait(angle)))
    cv.imwrite(str(out/'study.jpg'),np.hstack(views)[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,96])
