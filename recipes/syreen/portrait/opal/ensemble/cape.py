"""Private combined fit. Hold the crown registration while shaping a posterior fan."""
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.interpolate import CubicSpline
from opal import nape
from opal.ensemble import view
from opal.skin import skin_render as s

base=view.groom

@lru_cache(None)
def groom():
    h=nape.extend(base());p=h['points'][-12000:];roots=p[:,0].copy()
    rng=np.random.default_rng(6579);n=len(p)
    a=np.clip((roots[:,0]-478)/76+rng.normal(0,.22,n),-1.08,1.08)
    t=rng.uniform(-1,1,n);l=rng.standard_normal(n);phase=rng.uniform(0,6.28,n)
    def xyz(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),axis=1)
    guides=np.stack([roots,xyz(478+77*a,367-24*a*a+5*l,19+5*t),
        xyz(478+92*a,338+5*l,-29+19*a*a+10*t),xyz(479+91*a,288+10*t,-48+23*a*a+8*l),
        xyz(466+99*a,221+12*t,-46+16*a*a+7*l),xyz(449+100*a,168+20*t,-47+8*l),
        xyz(378+74*a,126+47*t,-86+19*l),xyz(286+50*a,143+42*t,-100+20*l),
        xyz(193+42*a,105+39*t,-134+20*l),xyz(119+30*a,107+38*t,-144+22*l),
        xyz(67+40*a,74+37*t,-139+27*l),xyz(-19+50*a+27*l,41+45*t,-137+24*l)])
    u=np.linspace(0,1,p.shape[1]);p[:]=CubicSpline(np.linspace(0,1,len(guides)),guides)(u).transpose(1,0,2)
    p[:,:,0]+=np.sin(u*37+phase[:,None])*(np.sin(np.pi*u)*6)
    p[:,:,1]+=np.sin(u*28+phase[:,None])*(np.sin(np.pi*u)*7)
    p[:,0]=roots
    # Reduce brush-like points where anterior locks land at the clavicle.
    q=h['points'][:-12000];which=(q[:,-1,1]<110)&(q[:,-1,2]>35)&~h['orange'][:-12000]
    q[which,:,2]-=u**3*88
    return h

@lru_cache(None)
def dressed():
    g=dict(np.load(view.Q/'opal/binding/garment.npz'));a=s.model()
    v,f,lab,attr=s.still.prepare(a,[(g['v'],g['f'])],True)
    lab[len(a['f']):]=g['mat'];attr[:len(a['v']),3:6]=attr[:len(a['v']),3:6].clip(.3,1)
    return v,f.astype('i'),lab,attr

def setup():
    view.dressed=dressed;view.groom=groom
    atlas=s.portrait_texture();s.still.portrait_texture=lambda:atlas

if __name__=='__main__':
    setup();out=view.HERE/'bound';out.mkdir();panels=[]
    for angle in (0,32,160):
        im,z,ids=view.render(angle);im=im.clip(0,255).astype('uint8')[:,:,::-1]
        if angle==0:cv.imwrite(str(out/'detail.jpg'),im[38:803,910:1930],[cv.IMWRITE_JPEG_QUALITY,97])
        panels.append(cv.resize(im,(972,428),interpolation=cv.INTER_AREA))
    cv.imwrite(str(out/'views.jpg'),np.vstack(panels),[cv.IMWRITE_JPEG_QUALITY,96])
