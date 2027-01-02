from test_pose import b,fit,solve,diagnose,np,sys
import surfaces,json
from scipy.optimize import least_squares
from collections import Counter
F=b['f'];vt,ft=diagnose.tags(F,len(b['v']))
ids=dict(zip(b['names'],range(len(b['names']))))
def contact(z):
 j=z['rest_joints'];a=j[ids['r_uparm']];d=j[ids['r_lowarm']]-a
 t=(z['rest'][F].mean(1)-a)@d/(d@d)
 return surfaces.contact(z['v'],F,np.flatnonzero((ft=='r_upperarm')&(t>.48)),np.flatnonzero(ft=='torso'),diagnose.crossings(z['v'],F),3.)
def gap(z):return contact(z)['gap_mm']
def native(r,p):
 p=p.astype('f');v,j,t=r.native(p,b['identity'],True)
 return dict(b,v=v,joints=j,params=p,root_translation_mm=t,offset=(np.array([790,570])-j[ids['r_lowleg'],:2]*[1,-1]*b['scale']).astype('f'))
def optimize(r,depth):
 init=b['params'].astype(float);free=r.free[r.free<50];lo=r.lo[free];hi=r.hi[free]
 def batch(x):
  p=np.tile(init,(len(x),1));p[:,free]=x;j=r.fk(p);g=lambda n:j[:,ids[n]]
  rows=[(x-init[free])/.65,(p[:,3:6]-init[3:6])/.08,(p[:,[7,9,11]]-p[:,[13,15,17]])/.42]
  rows.extend([(p[:,32:33]-.19)/.027,(p[:,25:26]-.24)/.035,(p[:,36:37]-.96)/.19])
  knee=g('r_lowleg');shift=knee-b['joints'][ids['r_lowleg']];shift[:,2]=0
  def target(n,a,w):rows.append((g(n)-a)/w)
  target('r_lowleg',[-217,-52,387],[18,8,24]);target('c_spine1',[105,0,-55],25);target('c_spine2',[220,36,-64],26);target('c_spine3',[375,135,-36],28)
  rows.append((g("r_uparm")[:,2:]-g("l_uparm")[:,2:]-92)/8);target('r_uparm',[300,208,65],[23,12,14]);target('l_uparm',[585,36,88],26)
  target('r_lowarm',[132,4,depth],[20,17,7]);target('l_lowarm',[630,-88,233],25)
  target('c_head',[476,228,116],30)
  rows.extend([(solve.unit(g('l_eye')-g('r_eye'))-[.985,.17,0])/.045,(solve.unit(sum(g(s+'_eye_null')-g(s+'_eye') for s in 'rl'))-[0,-.05,.999])/.024])
  for s in 'rl':
   for k in ('wrist','index_null','pinky_null','thumb_null'):
    n=s+'_'+k;target(n,b['joints'][ids[n]]+shift,[9,10,15] if k=='wrist' else [5,6,10])
  return np.concatenate(rows,axis=1)
 result=least_squares(lambda x:batch(x[None])[0],init[free],jac=lambda x:solve.jacobian(batch,x,lo,hi),bounds=(lo,hi),max_nfev=45)
 init[free]=result.x;return native(r,init)
def inspect(z):
 hits=diagnose.crossings(z['v'],F);print(Counter(map(tuple,ft[hits])),gap(z));print(z['joints'][[ids[n] for n in 'c_spine1 c_spine2 c_spine3 r_uparm l_uparm r_lowarm l_lowarm r_wrist l_wrist c_head'.split()]].round(),z['offset'])
if __name__=='__main__':
 r=solve.Rig();inspect(b)
 for depth in [207]:
  z=optimize(r,depth);np.savez('.work/%s.npz'%depth,**z);inspect(z)
