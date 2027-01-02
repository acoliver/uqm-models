import sys
sys.path.insert(0,'../inlet')
from verify import *
source=dict(np.load('../inlet/posed.npz'))
toes=[np.flatnonzero((vt==s+"_foot")&(source["rest"][:,2]>source["rest"][vt==s+"_foot",2].max()-25)) for s in "rl"]
legs=[F[np.isin(ft,[s+'_'+k for k in ('thigh','shin','foot')])] for s in 'rl']
edges=[np.unique(np.sort(np.vstack([f[:,[i,i-1]] for i in range(3)]),axis=1),axis=0) for f in legs]

def envelope(v,e,xs,sign):
    a,b=e.T
    u,w=v[a,0],v[b,0]
    i=np.searchsorted(xs,np.minimum(u,w));j=np.searchsorted(xs,np.maximum(u,w))
    k=np.repeat(np.arange(len(i)),j-i)
    col=np.arange(len(k))+np.repeat(i-np.cumsum(j-i)+j-i,j-i)
    t=(xs[col]-u[k])/(w[k]-u[k])
    h=sign*((1-t)*v[a[k],1]+t*v[b[k],1])
    top=np.full(len(xs),-np.inf);np.maximum.at(top,col,h)
    best=np.zeros(len(xs),int);m=h==top[col];best[col[m]]=k[m]
    return top,e[best]

def profile(v,xs):
    return sum(envelope(v,e,xs,s)[0] for e,s in zip(edges,[-1,1]))

def test(z):
    p=z['params'];v=z['v'].astype(float);j=dict(zip(ids,z['joints']))
    assert source.keys()==z.keys() and ((r.lo<=p)&(p<=r.hi)).all()
    for k,a in source.items():
        assert (a.shape,a.dtype)==(z[k].shape,z[k].dtype)
        if k not in ['params','v','joints']:assert np.array_equal(a,z[k])
    assert np.array_equal(p[np.r_[:50,68:len(p)]],source['params'][np.r_[:50,68:len(p)]])
    assert np.array_equal(z['identity'],np.load('../line/identity.npy'))
    for k,a in zip(['v','joints','root_translation_mm'],r.native(p,z['identity'],True)):assert np.array_equal(z[k],a)
    hits=diagnose.crossings(v,F);new=set(map(tuple,hits))-rest
    floor=np.array([v[m,1].min() for m in [masks[0],masks[4],masks[5]]]);print('floor hip calf foot, global',floor,v[:,1].min(),'new',Counter(tuple(ft[list(i)]) for i in new))
    for k in 'lowleg foot ball'.split():print(k,*[j[s+'_'+k] for s in 'rl'])
    xs=np.arange(np.ceil(v[edges[0].ravel(),0].min()*4)/4,-120,.25);h=profile(v,xs)
    print('front/rear orthographic overlap (rear reverses x)',xs[0],xs[-1],h.min(),xs[h.argmin()],'daylight mm',sum(h<0)/4,'profile',h[::160].round())
    print(surfaces.contact(v,F,ankle,shin,hits,3.))
    t=v[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);vn=np.zeros_like(v)
    for i in F.T:np.add.at(vn,i,n)
    vn=solve.unit(vn);a=np.unique(F[ankle]);a=a[norm(v[a]-j['r_foot'],axis=1)<65];t=t[shin]
    d,k=surfaces._nearest(v[a],t,t.min(1),t.max(1));other=solve.unit(n[shin[k]])
    good=(d<3)&(fit.dot(vn[a],other)<-.8)&(other[:,1]>.3)&(vn[a,1]<-.3)
    print('opposed ankle samples',good.sum(),v[a[good]].mean(0),'distances',d[good].round(2))
    dirs=[solve.unit(j[s+'_ball']-j[s+'_foot']) for s in 'rl'];angle=np.degrees(np.arccos(np.clip(dirs[0]@dirs[1],-1,1)));print('foot angle',angle,'knee flex',p[[53,62]])
    tips=[solve.unit(v[m].mean(0)-j[s+"_foot"]) for s,m in zip("rl",toes)]
    toe_angle=np.degrees(np.arccos(np.clip(tips[0]@tips[1],-1,1)))
    print("ankle to toe angle",toe_angle,"knee lead",j["r_lowleg"][2]-j["l_lowleg"][2])
    assert toe_angle<4
    assert not new and abs(floor[0]+175.34)<.5 and max(floor)<-171.3 and v[:,1].min()>=-177
    assert 120<j['r_lowleg'][2]-j['l_lowleg'][2]<230 and j['r_lowleg'][1]<-20 and p[62]<.28
    assert h.min()>=0 and good.sum()>=4 and angle<6
if __name__=='__main__':test(dict(np.load(sys.argv[1] if len(sys.argv)>1 else 'posed.npz')))
