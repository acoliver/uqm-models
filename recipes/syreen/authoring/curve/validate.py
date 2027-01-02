from rig import *
sys.path.insert(0,"../covefit")
from test_seat import seat,verify,c
from scipy.spatial import cKDTree
name=sys.argv[1]
if len(sys.argv)>3:
 donor=np.load(sys.argv[3])
 for k in ["identity","rest","rest_joints","f","names"]:np.testing.assert_array_equal(base[k],donor[k])
 np.testing.assert_array_equal(p[:7],donor["params"][:7])
 p[50:]=donor["params"][50:]
 base["params"][50:]=p[50:]
u=np.loadtxt('controls.txt');z,t=pose(u);q=z['params']
print(np.degrees(z['lilt_rad']))
assert np.all((q>=r.lo)&(q<=r.hi)) and np.all(abs(z['lilt_rad'])<=cap)
for sl in [slice(7),slice(50,None)]:np.testing.assert_array_equal(q[sl],base['params'][sl])
for k in ['root_translation_mm','rest','rest_joints','identity','f','names','pose_correctives']:np.testing.assert_array_equal(z[k],base[k])
assert np.max(abs(np.linalg.norm(t[:,3:7],axis=1)-1))<1e-5
length=lambda a:np.linalg.norm(a[1:]-a[m.parents[1:]],axis=1)
assert max(abs(length(z['joints'])-length(z['rest_joints'])))<.001
j=dict(zip(z['names'],z['joints']))
for k in 'c_spine2 c_spine3 c_neck c_head l_uparm l_lowarm l_wrist r_uparm r_lowarm r_wrist r_lowleg r_foot'.split():print(k,j[k])
gaze=m.solve.unit(sum(j[s+'_eye_null']-j[s+'_eye'] for s in 'rl')); print('gaze',gaze)
assert gaze[2]>.995 and j['c_head'][1]>178 and abs(j['l_uparm'][2]-j['r_uparm'][2])<75
assert abs(j["r_uparm"][1]-j["l_uparm"][1]-100)<18 and 55<=j["l_lowarm"][0]-j["l_uparm"][0]<=85
print("max segment error",max(abs(length(z["joints"])-length(z["rest_joints"]))))
raw=m.combine(z,t);bed=seat(raw);verify(raw,bed)
for stage,a in [('rig',z),('raw',raw),('bed',bed)]:
 v=a['v']; gap=cKDTree(v[m.vt=='r_hand']).query(v[m.vt=='l_hand'])[0].min()
 for dtype in [np.float32,np.float64]:
  hits=m.pairs(v.astype(dtype))-m.pairs(a['rest'].astype(dtype));print(stage,dtype,len(hits),sorted(hits)[:6],gap,v[:,1].min());assert not hits and gap>3
assert all(v[m.vt==s+'_hand',1].min()==-170.75 for s in 'rl')
for side in ("l_hand","r_hand"):
 for region in (np.flatnonzero(m.vt==side),gauge.IDS[side]):
  count=(v[region,1]==-170.75).sum();print(side,len(region),count);assert count>=3
xs=np.arange(np.ceil(v[c.edges[0].ravel(),0].min()*4)/4,-120,.25)
for deg in (0,6,-10):
 u=v.astype(float);u[:,1]=u@[0,np.cos(np.radians(deg)),np.sin(np.radians(deg))]; h=c.profile(u,xs);print('overlap',deg,h.min());assert h.min()>0
for stage,a in [('rig',z),('raw',raw),('bed',bed)]:
 path=name+'-'+stage+'.npz'
 if len(sys.argv)==2 or sys.argv[2]=='write':
  with open(path,'xb') as f:np.savez_compressed(f,**a)
 else:
  d=dict(np.load(path));assert a.keys()==d.keys()
  for k in d:np.testing.assert_array_equal(a[k],d[k])
print('PASS')
import rig
for path in ['../dune/coast-bed.npz',name+'-bed.npz']:
 v=np.load(path)['v'].astype(float)
 heights=rig.sample(v[rig.contour(v)],rig.xs[:,None])+170.75
 print(path,'mean front/back (z=0 bed datum), vertical gap mm',heights.mean(0))
print('elbow included angle',np.degrees(np.arccos(m.solve.unit(j['l_uparm']-j['l_lowarm'])@m.solve.unit(j['l_wrist']-j['l_lowarm']))))
