"""CPU pixel-centre orthographic renderer. Camera columns are right, down, toward eye."""
from pathlib import Path
import numpy as np
from numba import njit
from PIL import Image

W,H=1306,1204

@njit(cache=True)
def raster(p,f,w,h):
    z=np.full((h,w),-np.inf)
    ids=np.full((h,w),-1,np.int32)
    bary=np.zeros((h,w,3),np.float32)
    for t in range(len(f)):
        i,j,k=f[t]
        x,y,d=p[i]; u,v,e=p[j]; r,s,g=p[k]
        det=(u-x)*(s-y)-(v-y)*(r-x)
        if abs(det)<1.e-10: continue
        for row in range(max(0,int(min(y,v,s))),min(h,int(max(y,v,s))+1)):
            for col in range(max(0,int(min(x,u,r))),min(w,int(max(x,u,r))+1)):
                b=((col+.5-x)*(s-y)-(row+.5-y)*(r-x))/det
                c=((u-x)*(row+.5-y)-(v-y)*(col+.5-x))/det
                a=1.-b-c
                if min(a,b,c)<-1.e-9: continue
                depth=a*d+b*e+c*g
                if depth>z[row,col]:
                    z[row,col]=depth
                    ids[row,col]=t
                    bary[row,col,0]=a; bary[row,col,1]=b; bary[row,col,2]=c
    return z,ids,bary


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)


def normals(v,f):
    a,b,c=v[f].transpose(1,0,2)
    n=np.zeros_like(v)
    # Angle weighting keeps large adjacent triangles from flattening the lids.
    fn=unit(np.cross(b-a,c-a))
    for i in range(3):
        theta=np.arccos(np.clip((unit(b-a)*unit(c-a)).sum(1),-1,1))
        np.add.at(n,f[:,i],fn*theta[:,None])
        a,b,c=b,c,a
    return unit(n)


def gbuffer(v,f,cam):
    p=v@cam[:3]+cam[3]
    z,idx,b=raster(p,f,W,H)
    valid=idx>=0
    verts=f[idx[valid]]
    def interp(attr): return np.einsum('ij,ijk->ik',b[valid],attr[verts])
    rot=unit(cam[:3].T).T*[1,-1,1]
    n=unit(interp(normals(v,f)@rot))
    return p,z,valid,interp,n


def matte(n):
    light=n@unit(np.array([.34,.71,.8]))
    return np.clip(58+131*np.maximum(light,0)+35*np.maximum(n[:,2],0),0,255)


from fit import ramp
import cv2
cv2.setNumThreads(1)


def texture():
    ref=np.asarray(Image.open(Path(__file__).with_name('tide.png')).convert('RGB'))
    assert ref.shape==(H,W,3)
    outline=[(467,370),(474,291),(516,220),(585,201),(628,218),(680,225),
      (731,201),(755,188),(814,187),(897,232),(943,297),(955,339),
      (984,394),(988,476),(1003,508),(1034,534),(1031,627),(1016,715),
      (988,787),(937,859),(859,926),(795,944),(754,942),(708,924),
      (621,867),(565,813),(530,755),(500,650),(508,610),(494,569),
      (462,527),(446,465),(453,407)]
    # Remove a flyaway just inside the edge of the cheek.
    ref=ref.copy()
    hair=np.zeros((H,W),np.uint8)
    cv2.polylines(hair,[np.array([(943,517),(964,518),(982,512),(992,492)])],False,1,8)
    ref=cv2.inpaint(ref,hair,4,cv2.INPAINT_TELEA)
    mask=np.zeros((H,W),np.uint8)
    cv2.fillPoly(mask,[np.array(outline)],1)
    d=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    yy,xx=np.mgrid[:H,:W]
    protect=np.exp(-((yy-440)/90)**4-((xx-725)/255)**12)
    return ref,ramp(d/(65-52*protect))


def light(n,z,m):
    # Screen-space crease occlusion for the lids, ear folds and nostrils.
    ambient=np.zeros_like(z)
    for radius in (6,14,31):
        for j in range(8):
            dx,dy=np.rint(radius*np.array([np.cos(j*np.pi/4),np.sin(j*np.pi/4)])).astype(int)
            diff=np.roll(z,(-dy,-dx),axis=(0,1))[m]-z[m]
            projected=dx*n[:,0]-dy*n[:,1]+np.clip(diff,-120,120)*n[:,2]
            ambient[m]+=np.maximum(0,projected/np.hypot(radius,diff)-.06)*np.exp(-np.abs(diff)/55)
    ambient=cv2.GaussianBlur(ambient,(0,0),3.1)
    return np.clip(1-1.6*ambient[m]/24,.55,1)


def preview(a):
    cam=a['camera'].copy();cam[3,1]+=125
    v=a['fitted'];f=a['faces']
    p,z,m,interp,n=gbuffer(v,f,cam)
    rest=interp(a['rest']);x,y,d=rest.T
    keep=y>1501+np.maximum(0,101-d)*.73
    ao=light(n,z,m)
    clay=matte(n)*ao
    uv=interp(a['projected'])[:,:2].astype(np.float32)-.5
    ref,coverage=texture()
    def texels(t):
        return np.concatenate([cv2.remap(t,b[:,None,:],None,cv2.INTER_LINEAR)[:,0] for b in np.array_split(uv,32)])
    albedo=texels(ref)
    w=texels(coverage)*ramp((d-66)/34)
    diffuse=np.maximum(n@unit(np.array([.5,.53,.86])),0)
    fresnel=(1-n[:,2].clip(0,1))**3
    skin=(.48+.61*diffuse+.17*fresnel)*ao
    # Extend only the high-frequency grain of clean forehead skin to the scalp.
    patch=ref[243:332,566:773].astype(np.float32)
    high=patch-cv2.GaussianBlur(patch,(0,0),3.2)
    rng=np.random.default_rng(5)
    grain=rng.normal(0,1.0,(H,W,1))
    for scale in (1.,1.3):
        co=rng.normal(0,11,(20,16,2)).astype('f')
        yy,xx=np.indices((H,W),dtype=np.float32)
        field=cv2.resize(co,(W,H),interpolation=cv2.INTER_CUBIC)
        field+=np.dstack([xx,yy])*scale
        grain=grain+.46*cv2.remap(high,field,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    blank=(skin[:,None]*[104,129,161]+grain[m])
    rgb=blank*(1-w[:,None])+albedo*w[:,None]*(.96+.04*skin[:,None])
    yy,xx=np.mgrid[:H,:W]
    bg=np.exp(-((xx-720)/565)**2-((yy-550)/690)**2)
    for name,color in [('bald',rgb),('matte',clay[:,None]*[1,.99,.97])]:
        out=np.array([13,18,27])+bg[:,:,None]*[25,33,41]
        out[m]=np.where(keep[:,None],color,out[m])
        visible=np.zeros_like(m,dtype=np.uint8);visible[m]=keep
        border=cv2.morphologyEx(visible,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).astype(bool)
        out[border]=cv2.GaussianBlur(out,(3,3),.6)[border]
        im=Image.fromarray(np.rint(out.clip(0,255)).astype('uint8'))
        im.save(name+'-full.png')
        aligned=Image.new('RGB',(W,H))
        aligned.paste(im,(0,-125));aligned.paste(im.crop((0,H-1,W,H)).resize((W,125)),(0,H-125))
        aligned.save(name+'.png')

if __name__=='__main__':
    preview(dict(np.load('talana.npz')))
