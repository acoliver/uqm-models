"""Rest-pose arm anatomy as a displacement field on the base mesh (A-pose, bone-local).
Pure numpy: reads evidence/tailored_data.npz, writes a (N,3) delta for the 15586 base vertices.
Amplitudes are millimetres along the local skin normal. Frames: u along the bone, a anterior (-Y), l lateral.
"""
import sys, json
import numpy as np
D=np.load(sys.argv[1]); OUT=sys.argv[2]; P=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
p=D['p_mix']; N=len(p)
pn,pv=D['base_poly_n'],D['base_poly_v']
def sm(x): x=np.clip(x,0,1); return x*x*(3-2*x)
def ramp(x,a,b): return sm((x-a)/(b-a))
def g(x,c,s): return np.exp(-0.5*((x-c)/s)**2)
def wrapang(a): return (a+180)%360-180
# --- vertex normals of the rest mesh (area weighted through face normals)
off=np.concatenate([[0],np.cumsum(pn)]); nrm=np.zeros_like(p)
for k in (3,4):
    ids=np.where(pn==k)[0]
    if not len(ids): continue
    V=np.stack([pv[off[ids]+j] for j in range(k)],1)
    c=p[V]; fn=np.cross(c[:,2]-c[:,0],c[:,3 if k==4 else 1]-c[:,1]) if k==4 else np.cross(c[:,1]-c[:,0],c[:,2]-c[:,0])
    for j in range(k): np.add.at(nrm,V[:,j],fn)
nrm/= np.maximum(np.linalg.norm(nrm,axis=1,keepdims=True),1e-12)
_ax=np.array([.203,-.021,1.486]); _u=np.array([.181,-.002,-.207]); _u/=np.linalg.norm(_u)
_r=p-_ax; _r-=np.outer(_r@_u,_u); _k=(np.abs((p-_ax)@_u)<.2)&(np.linalg.norm(_r,axis=1)<.12)&(p[:,0]>.15)
if (np.einsum('ij,ij->i',nrm[_k],_r[_k])>0).mean()<.5: nrm=-nrm; print('normals flipped')
print('normal outward fraction',(np.einsum('ij,ij->i',nrm[_k],_r[_k])>0).mean())
# orientation check: normals on the arm skin should point away from the limb axis
# adjacency for smoothing
e=[]
for k in np.unique(pn):
    ids=np.where(pn==k)[0]; V=np.stack([pv[off[ids]+j] for j in range(k)],1)
    for j in range(k): e.append(np.stack([V[:,j],V[:,(j+1)%k]],1))
e=np.concatenate(e); e=np.concatenate([e,e[:,::-1]]);
def smooth_field(f,it=3,keep=None):
    deg=np.bincount(e[:,0],minlength=N).astype(float)
    for _ in range(it):
        acc=np.zeros_like(f); np.add.at(acc,e[:,0],f[e[:,1]]); f=.5*f+.5*acc/np.maximum(deg,1)[:,None] if f.ndim>1 else .5*f+.5*acc/np.maximum(deg,1)
    return f
W=lambda n: D['w_DEF-'+n]
delta=np.zeros_like(p); info={}
A={'S':np.array([.203,-.021,1.486]),'E':np.array([.384,-.023,1.279]),'W':np.array([.521,-.218,1.148])}
amp=dict(delt=11.,bic=11.,tri=9.,tri_groove=3.,elbow=-5.,brach=9.,flex=8.,wrist=-3.5,fore_base=4.)
amp.update(P.get('amp',{}))
for side,sg in (('L',1),('R',-1)):
    S,E,Wr=(A[k]*[sg,1,1] for k in 'SEW')
    up=W(f'upper_arm.{side}')+W(f'upper_arm.{side}.001'); fo=W(f'forearm.{side}')+W(f'forearm.{side}.001'); sh=W(f'shoulder-helper.{side}'); hd=W(f'hand.{side}')
    member=sm((up+fo+sh+hd-.25)/.55)
    segs=[]
    for nm,A0,B0 in (('up',S,E),('fo',E,Wr)):
        u=B0-A0; L=np.linalg.norm(u); u/=L
        a=np.array([0,-1.,0]); a-=u*(a@u); a/=np.linalg.norm(a)
        l=np.cross(a,u)
        if l[0]*sg<0: l=-l
        r=p-A0; t=r@u/L; ra=r@a; rl=r@l
        segs.append(dict(u=u,a=a,l=l,L=L,t=t,ra=ra,rl=rl,A0=A0))
    # which segment owns the vertex: by bone weights, shoulder helper counts for the upper arm
    own_up=(up+sh)/(up+sh+fo+1e-9)
    for si,(sd,wgt,nm) in enumerate(((segs[0],own_up,'up'),(segs[1],1-own_up,'fo'))):
        t,ra,rl=sd['t'],sd['ra'],sd['rl']
        # section centre per t bin (members only), smoothed
        bins=np.linspace(-.15,1.1,26); cen=np.zeros((len(bins),2));
        ok=(member>.5)&(wgt>.5)&(t>-.15)&(t<1.1)&(np.hypot(ra,rl)<.14)
        for i,b in enumerate(bins):
            k=ok&(abs(t-b)<.07)
            cen[i]=[(ra[k].max()+ra[k].min())/2,(rl[k].max()+rl[k].min())/2] if k.sum()>=5 else [np.nan,np.nan]
        for c in range(2):
            v=cen[:,c]; m=~np.isnan(v); v[~m]=np.interp(bins[~m],bins[m],v[m]); cen[:,c]=np.convolve(np.pad(v,3,mode='edge'),np.ones(7)/7,'valid')
        ca=np.interp(t,bins,cen[:,0]); cl=np.interp(t,bins,cen[:,1])
        phi=np.degrees(np.arctan2(rl-cl,ra-ca))        # 0 anterior, +90 lateral, 180 posterior, -90 medial
        rad=np.hypot(ra-ca,rl-cl)
        d=np.zeros(N)
        if nm=='up':
            # deltoid cap: lateral/anterior/posterior heads wrapping the shoulder, tapering to a V on the outer arm
            dphi=wrapang(phi-70);
            sig=70-45*ramp(t,.12,.5)
            d+=amp['delt']*g(dphi,0,sig)*ramp(t,-.12,.10)*(1-ramp(t,.30,.55))
            # biceps belly: anterior, slightly medial, peak mid arm, two-headed (short groove laterally)
            d+=amp['bic']*g(wrapang(phi-(-8)),0,36)*g(t,.55,.17)*(1-.0)
            # triceps horseshoe: lateral and long head with flat tendon between, converging toward the elbow
            lat=g(wrapang(phi-(150)),0,26)*g(t,.40,.17); lon=g(wrapang(phi-(-155)),0,26)*g(t,.42,.17)
            d+=amp['tri']*(lat+lon)
            d-=amp['tri_groove']*g(wrapang(phi-180),0,14)*g(t,.62,.14)
            # brachialis bulge lateral/anterior above the elbow
            d+=4.5*g(wrapang(phi-45),0,30)*g(t,.78,.10)
            # narrowing elbow
            d+=amp['elbow']*g(t,1.0,.09)
            # keep armpit/torso side and shoulder-torso seam clean
            d*=1-.85*g(wrapang(phi-(-90)),0,55)*(1-ramp(t,.55,.8))
        else:
            # forearm: brachioradialis (lateral-anterior), flexor mass (medial-anterior), extensor mass (posterior), taper to the wrist
            d+=amp['brach']*g(wrapang(phi-40),0,32)*g(t,.20,.14)
            d+=amp['flex']*g(wrapang(phi-(-45)),0,40)*g(t,.24,.16)
            d+=amp['fore_base']*g(wrapang(phi-150),0,45)*g(t,.18,.16)
            d+=amp['wrist']*ramp(t,.45,.9)
            # no change at the elbow boundary or at the hand seam
        d*=ramp(wgt*member,.15,.55)
        # fade near the wrist seam on the forearm and at the shoulder root for the upper arm
        if nm=='fo': d*=1-ramp(t,.93,1.08)
        delta+=d[:,None]*nrm*.001
        info[f'{side}_{nm}_max_mm']=float(abs(d).max())
delta=smooth_field(delta,2)
info['max_mm']=float(1000*np.linalg.norm(delta,axis=1).max()); info['n_moved']=int((np.linalg.norm(delta,axis=1)>.0005).sum())
np.save(OUT,delta); print(json.dumps(info))
