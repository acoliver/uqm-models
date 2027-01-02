from opal import recovery as r
from opal.circlet import gold
import numpy as np
from functools import lru_cache
import sys,cv2 as cv
from scipy.spatial import cKDTree


def geometry():
    theta=np.linspace(-1.6,1.6,241)
    x=478+94*np.sin(theta);y=317+.085*(x-478)-7*(1-np.cos(theta));z=84+105*np.cos(theta)
    band=np.stack([np.c_[x,y+k,z] for k in [-5,5]])
    theta=np.linspace(0,2*np.pi,97)
    return band,np.c_[478+13*np.cos(theta),317+13*np.sin(theta),np.full(97,191.)]

@lru_cache(None)
def waves():
    src=r.locks();p=src['points'].copy();ind=src['scalp_ids'].copy();streak=src['orange']
    v=r.s.model()['v'];sel=r.s.still.head()['ids'];sel=sel[v[sel,1]>319]
    tree=cKDTree(v[sel]);rng=np.random.default_rng(139)
    roots=p[:,0].copy();roots[streak]=[446,336,164]+rng.normal(size=(streak.sum(),3))*[1.6,2.5,1.6]
    ind[:]=sel[tree.query(roots)[1]]
    u=np.linspace(0,1,p.shape[1])[None,:,None];p+=(v[ind,None]-p[:,:1])*np.exp(-32*u)
    # Undulate entire locks together, keeping the roots attached.
    for j,group in enumerate(np.array_split(np.flatnonzero(~streak),40)):
        d=p[group]; y=d[:,:,1]; a=np.clip((320-y)/76,0,1)*np.clip((y-82)/52,0,1)
        d[:,:,0]+=a*(7*np.sin(y/16+j*.62)+4*np.sin(y/31+j))
        d[:,:,2]+=a*8*np.cos(y/19+j*.85);p[group]=d
    p[:,0]=v[ind]
    more=[];indices=[];shades=[]
    for side in [-1,1]:
        for lift in [0,5,10,15]:
            x=478;f=side;n=520
            crest=np.array([(x+f*8,329+lift,168),(x+f*16,340+lift,180),(x+f*44,340+lift,176),(x+f*68,335+lift,160),(x+f*82,290+lift,155),(x+f*80,255,135),(x+f*81,220,118),(x+f*92,178,90),(x+f*75,120,53),(x+f*69,48,-12)],float)
            ids=sel[tree.query(crest[0]+rng.normal(size=(n,3))*4)[1]]
            q=r._catmull_rom(crest,86)+rng.normal(size=(n,1,3))*[4,3,3]+np.sin(u*25+rng.random((n,1,3))*6.28)
            q+=(v[ids,None]-q[:,:1])*np.exp(-u*26)
            more.append(q.astype('f'));indices.append(ids);shades.append(rng.lognormal(0,.23,n).astype('f'))
        for j in range(7):
            f=side;t=j/6;z=174-19*t;x=478+f*(5+47*t);y=325-3*t+4*side
            guide=[(x,y,z),(x+f*11,y+6,z+6),(x+f*24,339-17*t,z+6),(478+f*73,345-26*t,z-3),(478+f*87,316-26*t,z-13),(478+f*76,277-20*t,z-18),(478+f*87,239-12*t,z-29),(478+f*77,199-16*t,z-54),(478+f*90,158-17*t,z-76),(478+f*71,100-15*t,z-106)]
            base=r._catmull_rom(np.array(guide),p.shape[1]);n=520
            ids=sel[tree.query(guide[0]+rng.normal(size=(n,3))*[4,3,4])[1]]
            q=base+rng.normal(size=(n,1,3))*[4,3,3]+1.2*np.sin(u*22+rng.random((n,1,3))*6.28)
            q+=(v[ids,None]-q[:,:1])*np.exp(-30*u)
            q[:,:,1]-=u[:,:,0]**3*rng.normal(17,13,(n,1))
            more.append(q.astype('f'));indices.append(ids);shades.append(rng.lognormal(0,.24,n).astype('f'))
    return dict(points=np.concatenate([p,*more]),scalp_ids=np.concatenate([ind,*indices]),orange=np.r_[streak,np.zeros(sum(map(len,indices)),bool)],shade=np.concatenate([src['shade'],*shades]))

def draw(im,z,cam):
    hair=waves();view=cam[:3,2];key=r.s.unit(np.array([-.58,.83,.33])+view)
    for sl in np.array_split(np.arange(len(hair['points'])),48):
        q=hair['points'][sl];p=q@cam[:3]+cam[3];t=r.s.unit(np.gradient(q,axis=1))
        glint=np.exp(-((t@key-.045)/.19)**2);shine=np.exp(-((t@key-.045)/.077)**2)
        kick=np.clip((453-q[:,:,0])/103,0,1)*np.exp(-((t@np.array([-.72,.51,-.26]))/.25)**2)
        fiber=np.array([16,14,19])+glint[:,:,None]*[29,27,28]+shine[:,:,None]*[21,21,21]+kick[:,:,None]*[91,54,27]
        orange=hair['orange'][sl];fiber[orange]=[110,49,25]+glint[orange,:,None]*[110,62,25]
        r.fibers(im,z,p,(fiber*hair['shade'][sl,None,None]).clip(0,255).astype('f'))
    bands,disc=geometry()
    for band in bands:
        src=gold._material()
        for i in range(len(band)-1):
            corners=np.array([band[i],band[i+1],band[i+1],band[i]])
            corners[:,1]+=[-2.7,-2.7,2.7,2.7]
            u=790+(i*4)%75; tc=np.array([[u,115],[u+4,115],[u+4,89],[u,89]])
            for tri in ([0,1,2],[0,2,3]):gold._triangle(im,z,cam,corners[tri],tc[tri],src)
    gold._medallion(im,z,cam,disc[:-1].mean(0))

if __name__=='__main__':
    out=r.P/sys.argv[1];out.mkdir();atlas=r.s.portrait_texture();r.s.still.portrait_texture=lambda:atlas
    r.groom=draw
    views=[r.portrait(yaw)[0] for yaw in (0,35,70)]
    cv.imwrite(str(out/'study.jpg'),np.hstack(views)[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,96])
