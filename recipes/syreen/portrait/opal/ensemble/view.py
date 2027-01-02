"""Private assembly of the registered portrait, dressed body, and rooted groom."""
from functools import lru_cache
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from opal import finish, recovery as r
from opal.fall import drape
from opal.skin import skin_render as s
from opal.circlet import gold

HERE=Path(__file__).resolve().parent
Q=HERE.parents[1]
cv.setNumThreads(1)

@lru_cache(None)
def groom():
    h=drape.waves(); q=h['points']; orange=h['orange']
    u=np.linspace(0,1,q.shape[1])[None,:]
    q[orange,:,2]+=22*np.sin(u*np.pi)**1.6
    # Sweep the short, blunt temple tips back into the long wave behind the raised arm.
    left=(q[:,-1,0]>315)&(q[:,-1,0]<425)&~orange
    rng=np.random.default_rng(1432); n=left.sum(); k=45
    start=q[left,k]; bias=rng.normal(0,1,(n,1)); t=np.linspace(0,1,q.shape[1]-k)[None,:]
    x=start[:,0:1]*(1-t)+(-45+bias*38)*t
    wave=np.sin(x/22+bias*.23)
    y=start[:,1:2]*(1-t)+t*(50+14*bias)+(wave*17+40)*np.sin(t*np.pi)
    z=start[:,2:3]*(1-t)**3+t*(-90+bias*8)-30*np.sin(t*np.pi)
    q[left,k:]=np.stack([x,y,z],axis=-1)
    # Feather the side lengths into distinct groups instead of a straight ledge.
    right=(q[:,-1,0]>500)&(q[:,-1,1]>36)
    phase=rng.normal(size=(right.sum(),1))
    q[right,:,0]+=u**3*(17*np.sin(17*u+.4*phase)+phase*9)
    q[right,:,1]-=u**4*(52+phase*18)
    q[right,:,2]-=u**4*58
    return h

def jewelry(rotation,delta):
    return tuple((a-drape._HEAD)@rotation.T+drape._HEAD+delta for a in finish.geometry())

@lru_cache(None)
def dressed():
    a=s.model();g=dict(np.load(Q/'opal/dress/garment.npz'))
    v,f,lab,attr=s.still.prepare(a,[(g['v'],g['f'])],True)
    lab[len(a['f']):]=g['mat'];n=len(a['v']);attr[:n,3:6]=np.maximum(attr[:n,3:6],.3)
    return v,f.astype('i'),lab,attr

def camera(angle):
    c=np.array(json.loads((Q/'keelcam/camera.json').read_text())['matrix']);c[3,:2]+=[-9,24];c[:,:2]*=2
    if angle:
        c[:3]=r.Rotation.from_euler('y',angle,degrees=True).as_matrix()@c[:3]
        c[3,0]=972-np.mean(np.percentile(s.model()['v']@c[:3,0],[0,100]))
    return c

def fabric(n,mat,view,ao):
    n=n.copy();n[n@view<0]*=-1
    key=s.unit(np.array([-.63,.72,.64]));half=s.unit(view+key)
    d=np.maximum(n@key,0);b=np.maximum(n@half,0);e=np.clip(1-n@view,0,1)
    spec=.65*b**16+1.42*b**120+.62*np.maximum(n@s.unit(view+[1,.35,-.28]),0)**48
    metal=(.32+.58*d+.11*np.sin(13*n[:,1])+e**2*.29)[:,None]*[224,143,57]+spec[:,None]*[255,212,167]
    metal[mat==3]*=[.87,.77,.65];velvet=(.41+.84*d)[:,None]*[91,25,68]+(e**2*.52+b**21*.32)[:,None]*[126,75,120]
    return np.where((mat==1)[:,None],velvet,metal)*np.clip(ao,.28,1)[:,None]**.55

def paint_hair(im,z,c,rotation=np.eye(3),delta=np.zeros(3)):
    h=groom();key=s.unit(np.array([-.58,.83,.33])+c[:3,2]);origin=drape._HEAD
    for sl in np.array_split(np.arange(len(h['points'])),48):
        q=h['points'][sl];w=np.clip((q[:,:,1:2]-67)/157,0,1);w=w*w*(3-2*w)
        q=q+w*((q-origin)@rotation.T+origin+delta-q)
        t=s.unit(np.gradient(q,axis=1));glint=np.exp(-((t@key-.045)/.19)**2)
        kick=np.clip((456-q[:,:,0])/115,0,1)*np.exp(-((t@np.array([-.72,.51,-.26]))/.24)**2)
        col=np.array([14,12,18])+glint[:,:,None]*[45,43,46]+kick[:,:,None]*[83,46,20]
        orange=h['orange'][sl];col[orange]=[133,52,16]+glint[orange,:,None]*[113,67,27]
        r.fibers(im,z,q@c[:3]+c[3],(col*h['shade'][sl,None,None]).clip(0,255).astype('f'))
    bands,disc=jewelry(rotation,delta)
    for band in bands:
        for i in range(len(band)-1):
            quad=band[[i,i+1,i+1,i]]+np.array([-2.7,-2.7,2.7,2.7])[:,None]*rotation[:,1]
            u=790+(i*4)%75;tc=np.array([[u,115],[u+4,115],[u+4,89],[u,89]])
            for tri in ([0,1,2],[0,2,3]):gold._triangle(im,z,c,quad[tri],tc[tri],gold._material())
    angle=np.linspace(0,2*np.pi,len(disc));uv=np.c_[665+80*np.cos(angle),132+80*np.sin(angle)]
    center=disc[:-1].mean(0)
    for i in range(len(disc)-1):
        gold._triangle(im,z,c,np.vstack([center,disc[i:i+2]]),np.vstack([[665,132],uv[i:i+2]]),gold._material())

def render(angle=0):
    v,f,lab,attr=dressed();c=camera(angle);h,w=856,1944
    z,idx,bary=s.raster(v@c[:3]+c[3],f,w,h);mask=idx>=0;ids=np.where(mask,lab[idx],-1)
    yy,xx=np.mgrid[:h,:w];im=s.still.backdrop(xx/w,yy/h).astype('f');view=c[:3,2]
    for row in range(0,h,64):
        rr=slice(row,row+64);use=mask[rr];tri=idx[rr][use];m=lab[tri];body=m==0
        at=np.einsum('ij,ijk->ik',bary[rr][use],attr[f[tri]]);col=np.empty((len(at),3),'f')
        if body.any():
            a=at[body].copy();orig=a[:,6:9].copy();a[:,6]=1000
            color=s.still.shade(a,m[body],view)
            col[body]=color*[1.07,1.07,1.06]+[4,3,4]
        if (~body).any():col[~body]=fabric(s.unit(at[~body,:3]),m[~body],view,at[~body,3])
        im[rr][use]=col
    paint_hair(im,z,c)
    return im,z,ids

if __name__=='__main__':
    out=HERE/sys.argv[1];out.mkdir();atlas=s.portrait_texture();s.still.portrait_texture=lambda:atlas
    views=[]
    for angle in [0,32,-40,160]:
        im,z,ids=render(angle);print(angle,np.unique(ids,return_counts=True)[1]);im=im.clip(0,255).astype('uint8')[:,:,::-1]
        if angle==0:cv.imwrite(str(out/'detail.jpg'),im[30:812,924:1934],[cv.IMWRITE_JPEG_QUALITY,96])
        views.append(cv.resize(im,(972,428),interpolation=cv.INTER_AREA))
    cv.imwrite(str(out/'views.jpg'),np.vstack(views),[cv.IMWRITE_JPEG_QUALITY,95])
