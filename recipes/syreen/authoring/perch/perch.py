import sys
sys.path.insert(0,'../sound')
from test import *
import torch
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
sys.path[:0]=['../port','../arc']
import expression
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('studio_fit','../port/fit.py')
studio=importlib.util.module_from_spec(spec);spec.loader.exec_module(studio)
source=dict(np.load('../shoalleg/posed.npz'))
base=dict(np.load('../arch/posed.npz'))
parents=np.asarray(r.skeleton.joint_parents,dtype=int)
pivot=ids['c_spine2']
branch=np.arange(len(parents))==pivot
for i in range(1,len(branch)):branch[i]|=branch[parents[i]]
x=source['rest'][:,0]
contacts=[abs(x-348)<30,vt=='l_hand',vt=='r_hand']
rest=pairs(source['rest'])
deg=16.
refine=False
char=r.model.character_torch

def bend(state,angle):
    a=np.radians(angle)/2;c,s=np.cos(a),np.sin(a)
    out=state.clone();t=state[:,branch];o=state[:,pivot:pivot+1,:2]
    X,Y=(t[:,:,:2]-o).unbind(-1)
    out[:,branch,:2]=o+torch.stack(((1-2*s*s)*X-2*c*s*Y,2*c*s*X+(1-2*s*s)*Y),-1)
    X,Y,Z,W=t[:,:,3:7].unbind(-1)
    out[:,branch,3:7]=torch.stack((c*X-s*Y,c*Y+s*X,c*Z+s*W,c*W-s*Z),-1)
    return out

def fk(a):
    t=bend(r.skeleton(torch.as_tensor(a,dtype=torch.float64)@r.transform.T),deg).numpy()
    return (t[:,:,:3]-t[:,1:2,:3])*10

def skinned(angle,fun,*args):
    hook=char.skeleton.register_forward_hook(lambda m,i,s:bend(s,angle))
    try:return fun(*args)
    finally:hook.remove()

@torch.no_grad()
def evaluate(q,angle):
    q=q.astype('f');assert ((q>=r.lo)&(q<=r.hi)).all()
    v,t=skinned(angle,r.model,torch.tensor(source['identity'][None]),torch.tensor(q[None]),torch.zeros(1,r.model.get_num_face_expression_blendshapes()),True)
    t=t[0].numpy();j=t[:,:3]*10;o=j[1]
    return dict(source,v=v[0].numpy()*10-o,joints=j-o,root_translation_mm=o,params=q,thoracic_deg=np.array(angle)),t

def combine(z,state):
    assert 'studio_head_state' not in z
    neutral=char.skeleton(torch.zeros(1,r.transform.shape[0])).detach().numpy()[0]
    a=dict(z)
    for k,t,prefix in [('rest',neutral,'rest_'),('v',state,'')]:
        a[k]=studio.apply(z[k],t,r.names)
        a['studio_'+prefix+'head_state']=t[ids['c_head']]
    a.update(expression.correct(a));return a
free=r.free[(r.free>=6)&(r.free<50)]
lo,hi=r.lo[free],r.hi[free]
p=source['params'].astype(float);p[free]=base['params'][free];start=p.copy()
def batch(u):
    a=np.tile(p,(len(u),1)); a[:,free]=u
    return a

def style(u):
    j=fk(batch(u)); g=lambda n:j[:,ids[n]]
    rows=[(u-start[free])/.7]
    def t(n,v,w):rows.append((g(n)-v)/w)
    t('l_uparm',[610,40,0],[22,10,23]);t('r_uparm',[345,180,40],[20,20,22])
    d=g('r_uparm')-g('l_uparm');rows.extend([d[:,2]/13,(d[:,1]+.47*d[:,0])/18])
    t('c_head',[490,182,65],[18,9,35]);t('l_lowarm',[663,-137,235],[36,5,32]);t('r_lowarm',[190,10,210],[45,10,14])
    for s,X in [('l',445),('r',175)]:
        t(s+'_wrist',[X,-115,390],[26,15,33])
        for digit in ['index','thumb','pinky']:
            n=s+'_'+digit+'_null';w=s+'_wrist'
            rows.append((g(n)-g(w)-(base['joints'][ids[n]]-base['joints'][ids[w]]))/28)
    rows.append((g('l_wrist')-g('r_wrist')-[270,0,0])/[22,30,45])
    rows.extend([(solve.unit(g('l_eye')-g('r_eye'))-[1,-.04,0])/.04,(solve.unit(sum(g(s+'_eye_null')-g(s+'_eye') for s in 'rl'))-[0,-.04,1])/.017])
    rows.append((g("c_head")-g("r_uparm")-[161,0,70])/[35,10,80])
    if refine:
        t("r_uparm",[345,180,60],[5,9,40]);t("l_uparm",[610,40,0],[16,6,40]);t("r_lowarm",[190,10,220],[18,12,35]);t("c_head",[490,180,90],[12,9,50])
    return np.column_stack(rows)
def fresh():
    res=least_squares(lambda u:style(u[None])[0],start[free],jac=lambda u:solve.jacobian(style,u,lo,hi),bounds=(lo,hi),max_nfev=120)
    p[free]=res.x
    z,t=evaluate(p,deg);j=z['joints'];print('fk',abs(j-fk(p[None])[0]).max(),Counter(map(tuple,ft[list(pairs(z['v'])-rest)])))
    for n in 'c_head r_uparm l_uparm r_lowarm l_lowarm r_wrist l_wrist'.split():print(n,j[ids[n]])
if __name__=='__main__':fresh()
