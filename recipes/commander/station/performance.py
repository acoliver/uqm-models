"""Frontal speech study. Tern's registered skin plus the moving oral mesh."""
import json, math
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from dental import Dental
from human_face.speech import gestures

ASSETS = Path(__file__).resolve().parent / 'assets'
cv.setNumThreads(1)


def track(label):
    data=json.loads((ASSETS / (label+'.json')).read_text())
    if not data['phones']:
        raise ValueError('missing phones: '+label)
    return data['phones']


def channels(row,pcm,n):
    sound=np.frombuffer(pcm,dtype="<i2").astype(float)
    times=np.arange(n)/24
    off=np.rint((times+.026)*11025).astype(int)
    right=max(6000,int(off[-1])+700-len(sound)-350) if n else 6000
    rms=np.sqrt(np.mean(np.pad(sound,(350,right))[off[:,None]+np.arange(700)]**2,axis=1))
    power=gaussian_filter1d(rms,.64)/max(1e-8,np.percentile(rms,86))
    phones=row.get('phones')
    generated=phones is not None
    if not generated:
        phones=track(row['id'])
    else:
        phones=[(phone.upper(),start,end) for phone,start,end in phones]
    g=gestures(phones,np.clip(power**.55-.038,0,1),bridge_gaps=generated)
    # Use deterministic gaps near a clause break for occasional blinks.
    rng=np.random.default_rng(sum(ord(c)*(i+7) for i,c in enumerate(row['id'])))
    blink=np.zeros(n); i=rng.integers(61,110)
    while i+9<n:
        j=i+np.argmin(power[i:min(n-7,i+24)])
        blink[j-2:j+4]=[.07,.55,1.,.84,.4,.09];i=j+rng.integers(72,148)
    return g,blink


@njit(cache=True)
def raster(v,f,pal,parts):
    # Supersampled orthographic depth buffer for teeth, tongue, gum and floor.
    buf=np.empty((112,320,3),np.uint8); buf[:]=10
    depth=np.full((112,320),-1e6)
    for k in range(len(f)):
        a,b,c=f[k]; ax,ay,az=v[a]; bx,by,bz=v[b]; cx,cy,cz=v[c]
        xmin=max(0,math.ceil(min(ax,bx,cx)));xmax=min(319,math.floor(max(ax,bx,cx)))
        ymin=max(0,math.ceil(min(ay,by,cy)));ymax=min(111,math.floor(max(ay,by,cy)))
        if xmax<xmin or ymax<ymin:continue
        dx=bx-ax;dy=by-ay;ex=cx-ax;ey=cy-ay
        det=dx*ey-dy*ex
        if abs(det)<1e-8:continue
        nx=(dy*(cz-az)-(bz-az)*ey)*5.333/det;ny=((bz-az)*ex-dx*(cz-az))*5.333/det
        lum=(.61+.39*max(0.,(.93-.4*nx-.38*ny)/math.sqrt(1+nx*nx+ny*ny)))
        lum*=.87 if parts[k]==3 else .59 if parts[k]==5 else .68
        for y in range(ymin,ymax+1):
            for x in range(xmin,xmax+1):
                r=((x-ax)*ey-(y-ay)*ex)/det;s=(dx*(y-ay)-dy*(x-ax))/det
                if min(r,s,1-r-s)<-1e-6:continue
                z=az+r*(bz-az)+s*(cz-az)
                if z>depth[y,x]:
                    depth[y,x]=z
                    shade=lum*max(.24,min(1.,1-(150-z)*.025))
                    for h in range(3):buf[y,x,h]=min(255,5+pal[k,2-h]*shade)
    return buf


@lru_cache(None)
def model():return Dental()


@lru_cache(640)
def inside(jaw,tip):
    m=model();v,f,p=m.pose(jaw/42,tip/10,.12+.6*tip/10)
    v=v.copy();v[:,0]=160+v[:,0]*5.3333;v[:,1]=32+(1554-v[:,1])*5.3333
    return cv.GaussianBlur(cv.resize(raster(v,f,p,m._face_parts),(160,56),interpolation=cv.INTER_AREA),(5,5),.72)


@njit(cache=True,inline='always')
def ramp(t):
    t=min(max(t,0.),1.);return t*t*(3.-2.*t)


@njit(cache=True)
def deform(base,x0,y0,s,cy,params,blink,teeth,seam):
    op,rounding,wide,tongue,bite=params
    h,w=base.shape[:2];out=base.copy()
    for i in range(h):
        y=(i+y0-cy)/s+533
        if y<455 and blink==0:continue
        for j in range(w):
            x=(j+x0-640)/s; a=abs(x); dx=0.;dy=0.;alpha=0.;shade=1.
            if y<455:
                side=1 if x>0 else -1
                r=(a-86)/41
                if abs(r)>1.18 or y<294 or y>380:continue
                top=336+14*r*r+side*1.2; bottom=357-6*r*r
                weight=blink*ramp((1.11-abs(r))/.27)
                d=(bottom-top)*weight
                upper=top+.87*d; lower=bottom-.13*d
                if y<upper:
                    dy=(upper-top)*ramp((y-295)/(upper-295))
                elif y>lower:
                    dy=(lower-bottom)*ramp((380-y)/(380-lower))
                else:dy=y-top-(y-upper)*(bottom-top)/max(.1,lower-upper)
                shade-=.33*weight*ramp(1.-abs(y-upper)/3.3)
            else:
                if a>=157 or y>=731:continue
                scale=1.+(.095*wide-.275*rounding)*ramp((136-a)/73)*ramp((86-abs(y-533))/56)
                u=x/scale; dx=x-u
                center=seam[min(319,max(0,round(u)+160))]
                r=abs(u)/70.
                exposure=ramp(op/.115)
                arc=max(0.,1.-(r*(1.+.5*rounding))**2)**(.73-.2*rounding)
                gather=ramp((1.-r*(1.+.5*rounding))/.37)
                top=center-(4.0*op+exposure*(3.2*wide+4.5*bite-5.7*rounding))*arc
                bot=center+(24.5*op+exposure*(1.8*wide+6.4*rounding-5.8*bite))*arc
                # Slightly straighten the cusp toward the corners as the seal opens.
                top+=(531.-center)*gather*min(1.,2*op)*.52
                bot+=(534.-center)*gather*min(1.,2*op)*.73
                if y<top:
                    dy=(top-center)*ramp((y-456)/(top-456))
                else:
                    chin=18.8*op*ramp((155-a)/86)
                    dy=(bot-center)+(chin-bot+center)*ramp((y-bot)/57.)
                    dy*=ramp((731-y)/73)
                alpha=ramp((min(bot-y,y-top)+.9)/1.9)*ramp((bot-top)/2.6)
                if alpha>0:
                    iy=max(0,min(55,round(y-533)+16));ix=max(0,min(159,round(x)+80))
                    cover=(.53+.47*ramp((y-top)/6))*(.64+.36*ramp((bot-y)/6))
                    cover*=(.2+.8*ramp((1.-r*(1.+.5*rounding))/.69))*(.89-.48*rounding)
                shade-=.07*op*ramp((14-abs(y-bot-3))/10)*arc
            if dx==0 and dy==0 and alpha==0:continue
            xx=j-dx*s; yy=i-dy*s
            ix0=math.floor(xx);iy0=math.floor(yy)
            if not(0<=ix0<w-1 and 0<=iy0<h-1):continue
            fx=xx-ix0;fy=yy-iy0
            for k in range(3):
                p=(base[iy0,ix0,k]*(1-fx)+base[iy0,ix0+1,k]*fx)*(1-fy)+(base[iy0+1,ix0,k]*(1-fx)+base[iy0+1,ix0+1,k]*fx)*fy
                if alpha>0:p=p*(1-alpha)+alpha*teeth[iy,ix,k]*cover
                out[i,j,k]=round(shade*p)
    return out


class Stage:
    def __init__(self,close=False):
        bg=cv.resize(cv.imread(str(ASSETS / 'window.png')),(1280,720),interpolation=cv.INTER_AREA)
        bg=cv.GaussianBlur(bg,(17,17),3.8)*.76
        src=cv.imread(str(ASSETS / (('front' if close else 'pose')+'.png')))
        s=1. if close else .627
        src=cv.resize(src,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
        h,w=src.shape[:2];src=src[:720]
        left=640-w//2
        region=bg[:,left:left+w]
        mat=np.clip(np.max(abs(src.astype(float)-[21,16,13]),axis=2)/11,0,1)
        mat=cv.GaussianBlur(mat,(3,3),.48)[:,:,None]
        region[:]=src*mat+region*(1-mat)
        self.base=np.ascontiguousarray(np.rint(bg).astype(np.uint8))
        self.s=1. if close else .627*.588445
        self.cy=533 if close else 221.
        self.x,self.y,w,h=(470,280,340,440) if close else (576,126,128,174)
        self.img=self.base[self.y:self.y+h,self.x:self.x+w].copy()
        self.seam=np.interp(np.arange(-160,160),[-80,-69,-55,-43,-27,-11,3,18,28,40,55,68,78],[536,530,530,529,531,532,533,533,532,529,529,528,533])

    def draw(self,g,blink):
        op,rounding,wide,tip,bite=g
        teeth=inside(round(42*min(1.,op*1.02+.06*wide)),round(10*tip))
        return self.x,self.y,deform(self.img,self.x,self.y,self.s,self.cy,np.asarray(g,float),float(blink),teeth,self.seam)

    def frames(self,row,pcm,nframes):
        g,blink=channels(row,pcm,nframes)
        for v,b in zip(g,blink):yield self.draw(v,b)
