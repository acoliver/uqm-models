import sys;sys.path.insert(0,'../curve')
from rig import *
from scipy.optimize import minimize
base=dict(np.load('../curve/curve-rig.npz'))
u=seed=np.loadtxt('../curve/controls.txt')
assert np.array_equal(pose(u)[0]['v'],base['v'])
for col in range(len(u)):
 a=u.copy();a[col]+=.001 if a[col]+.001<hi[col] else -.001
 assert lo[col]<=a[col]<=hi[col]
 z,t=pose(a);assert not np.array_equal(z['v'],base['v']) and not np.array_equal(t,base['lilt_state'])
 for n in ['l_upleg','r_upleg','l_lowleg','r_lowleg','l_foot','r_foot']:assert np.array_equal(z['joints'][ids[n]],base['joints'][ids[n]]),col
contacts=[gauge.IDS[k] for k in ['l_elbow','l_hand','r_hand','ribs','flank','global']]
seen=set();best=np.inf
for i in range(36):
    z=pose(u)[0];v=z['v'].astype(float);hits=pairs(v)-rest
    bottom=[a[v[a,1].argmin()] for a in contacts]
    bottom.extend(np.flatnonzero((v[:,1]<-166)&(v[:,0]>50)))
    seen.update(hits)
    tri=F[np.array(sorted(seen),int).reshape(-1,2)]
    rows=[];sign=[];guard=[]
    for mask,target in [((vt=='r_upperarm')&(x<-207),ft=='torso'),(vt=='l_hand',ft=='r_hand')]:
        a=np.flatnonzero(mask);f=F[target];t=v[f]
        _,n=surfaces._nearest(v[a],t,t.min(1),t.max(1));q,d=fit.closest(v[a],t[n]);k=abs(d).argsort()[:28]
        rows.extend(np.column_stack((a[k],f[n[k]])));sign.extend(np.sign(d[k]))
    rows=np.array(rows)
    edge=contour(v)
    idx=np.unique(np.r_[edge.ravel(),tri.ravel(),rows.ravel(),bottom]);mapping=np.zeros(len(v),int);mapping[idx]=np.arange(len(idx))
    step=np.where(u+.001<hi,.001,-.001);probes=np.vstack((u,u+np.diag(step)))
    pos=skinned(deg,fit.skin_samples,r,unpack(probes),b['identity'],idx).astype(float);pos+=v[idx]-pos[0]
    A,B=pos[:,mapping[tri]].transpose(2,0,1,3,4);sat=fit.sat(A,B)
    pts=pos[:,mapping[rows[:,0]]];t=pos[:,mapping[rows[:,1:]]]
    q,d=fit.closest(pts.reshape(-1,3),t.reshape(-1,3,3));sep=d.reshape(len(pos),-1)*sign
    j=fk(unpack(probes));g=lambda n:j[:,ids[n]]
    limit=.012 if i<22 else .002
    h=pos[:,mapping[bottom],1]
    dz=g('r_uparm')[:,2]-g('l_uparm')[:,2]
    sweep=g('l_lowarm')[:,0]-g('l_uparm')[:,0]
    gaze=solve.unit(sum(g(s+'_eye_null')-g(s+'_eye') for s in 'rl'))
    rows=[(sweep-68)/2,(probes-seed)/.08,(g("r_uparm")[:,2]-45)/.65,(g("l_uparm")[:,2]-2.3)/.35,(g("c_head")[:,2]-76)/2,(gaze-[0,-.035,1])/.009,(h[:,:5]+[175,175,175,171,178.35])/[.6,.6,.6,.4,.12],(sep[:,0]-2)/.6]
    for n,w in zip('l_uparm r_uparm c_head c_spine3 l_lowarm l_wrist r_lowarm r_wrist'.split(),[10,12,9,10,9,10,15,12]):
        rows.append((g(n)-base['joints'][ids[n]])/w)
    for s in 'rl':
        w=s+'_wrist'
        for d in ['thumb','middle','pinky','index']:
            n=s+'_'+d+'_null';rows.append((g(n)-g(w)-base['joints'][ids[n]]+base['joints'][ids[w]])/[21,8,21])
    rows.append((solve.unit(g('l_eye')-g('r_eye'))-[.995,.1,0])/.013)
    dy=g("r_uparm")[:,1]-g("l_uparm")[:,1]
    rows.extend([(dy-90)/2,(g("c_head")-g("c_neck")-[32,94,9])/5])
    curve=sample(pos[:,mapping[edge]],xs[:,None])
    rows.append(((curve+170)/4).reshape(len(pos),-1))
    print(curve[0].mean(0)+170.75)
    eq=np.column_stack(rows)
    guardval=np.column_stack(((sep-np.repeat([1.5,8],28))*4,(sat-.002)*120,(74-abs(dz))*3,(g('c_head')[:,1]-180)*3,(h+178.60)*5))
    print('arm',sep[0,0]);np.savetxt('.work/b%d'%i,u)
    score=np.linalg.norm(eq[0])+0; print(i,set((ft[a],ft[b]) for a,b in hits),h[0,:6].round(2),round(score,2),np.round([sweep[0],dz[0],g('r_uparm')[0,1],g('c_head')[0,1],g('l_wrist')[0,2],g('r_wrist')[0,2]],1))
    print("depth",*[round(float(g(n)[0,2]),2) for n in ("r_uparm","l_uparm","c_head")],dy[0],solve.unit(g("l_eye")-g("r_eye"))[0])
    if g("l_uparm")[0,2]<=2.87 and g("c_head")[0,2]<81.79 and not hits and h[0,3]<-168 and max(abs(h[0,:3]+175))<2 and h[0].min()>=-178.75 and abs(dz[0])<75 and gaze[0,2]>.995 and g('c_head')[0,1]>178 and abs(dy[0]-100)<18 and 55<=sweep[0]<=85 and score<best and sweep[0]>50.05:
        best=score;np.savetxt("controls.txt",u)
    def jac(a):
        return ((a[1:] - a[0]) / step[:, None]).T
    J = jac(eq)
    K = jac(guardval)
    reg = 24

    def obj(delta):
        a = eq[0] + J @ delta
        c = np.minimum(guardval[0] + K @ delta, 0)
        return (0.5 * (a @ a + c @ c + reg ** 2 * (delta @ delta)), a @ J + c @ K + reg ** 2 * delta)
    result = minimize(obj, np.zeros(len(u)), jac=True, method='L-BFGS-B', bounds=list(zip(np.maximum(-limit, lo - u), np.minimum(limit, hi - u))), options={'maxiter': 450, 'ftol': 1e-08})
    u = np.clip(u + result.x, lo, hi)
