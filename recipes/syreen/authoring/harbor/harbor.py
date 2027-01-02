import sys
sys.path.insert(0,'../perch')
from perch import *
source=dict(np.load('../lantern/posed.npz'))
p=source['params'].astype(float);start=p.copy()
scap=19.
shoulder=ids['r_clavicle']
arm=np.arange(len(parents))==ids['r_uparm']
for i in range(1,len(arm)):arm[i]|=arm[parents[i]]
contacts=contacts+[(vt=='torso')&(source['rest'][:,1]>90)&(source['rest'][:,1]<260)]

def rotate(state,angle,extra):
    state=bend(state,angle)
    pivot=shoulder;branch=arm;angle=extra
    a=np.radians(angle)/2;c,s=np.cos(a),np.sin(a)
    out=state.clone();t=state[:,branch];o=state[:,pivot:pivot+1,:2]
    X,Y=(t[:,:,:2]-o).unbind(-1)
    out[:,branch,:2]=o+torch.stack(((1-2*s*s)*X-2*c*s*Y,2*c*s*X+(1-2*s*s)*Y),-1)
    X,Y,Z,W=t[:,:,3:7].unbind(-1)
    out[:,branch,3:7]=torch.stack((c*X-s*Y,c*Y+s*X,c*Z+s*W,c*W-s*Z),-1)
    # World Y turn about c_spine2, after depression
    branch=thorax;pivot=ids["c_spine2"]
    c,s=np.cos(np.radians(yaw)/2),np.sin(np.radians(yaw)/2)
    t=out[:,branch].clone();o=state[:,pivot:pivot+1,:3]
    X,Y,Z=(t[:,:,:3]-o).unbind(-1)
    out[:,branch,:3]=o+torch.stack(((1-2*s*s)*X+2*c*s*Z,Y,-2*c*s*X+(1-2*s*s)*Z),-1)
    X,Y,Z,W=t[:,:,3:7].unbind(-1)
    out[:,branch,3:7]=torch.stack((c*X+s*Z,c*Y+s*W,c*Z-s*X,c*W-s*Y),-1)
    # Counterturn at spine3 to retract chest while retaining shoulder slope.
    branch=upper;pivot=ids["c_spine3"]
    c,s=np.cos(np.radians(counter)/2),np.sin(np.radians(counter)/2)
    t=out[:,branch].clone();o=out[:,pivot:pivot+1,:3].clone()
    X,Y,Z=(t[:,:,:3]-o).unbind(-1)
    out[:,branch,:3]=o+torch.stack(((1-2*s*s)*X+2*c*s*Z,Y,-2*c*s*X+(1-2*s*s)*Z),-1)
    X,Y,Z,W=t[:,:,3:7].unbind(-1)
    out[:,branch,3:7]=torch.stack((c*X+s*Z,c*Y+s*W,c*Z-s*X,c*W-s*Y),-1)
    c,s=np.cos(np.radians(roll)/2),np.sin(np.radians(roll)/2)
    t=out[:,branch].clone()
    X,Y,Z=(t[:,:,:3]-o).unbind(-1)
    out[:,branch,:3]=o+torch.stack((X,(1-2*s*s)*Y-2*c*s*Z,2*c*s*Y+(1-2*s*s)*Z),-1)
    X,Y,Z,W=t[:,:,3:7].unbind(-1)
    out[:,branch,3:7]=torch.stack((c*X+s*W,c*Y-s*Z,c*Z+s*Y,c*W-s*X),-1)
    branch=fore;pivot=ids["r_lowarm"]
    c,s=np.cos(np.radians(fan)/2),np.sin(np.radians(fan)/2)
    t=out[:,branch].clone();o=out[:,pivot:pivot+1,:3].clone()
    X,Y,Z=(t[:,:,:3]-o).unbind(-1)
    out[:,branch,:3]=o+torch.stack(((1-2*s*s)*X+2*c*s*Z,Y,-2*c*s*X+(1-2*s*s)*Z),-1)
    X,Y,Z,W=t[:,:,3:7].unbind(-1)
    out[:,branch,3:7]=torch.stack((c*X+s*Z,c*Y+s*W,c*Z-s*X,c*W-s*Y),-1)
    return out
def fk(a):
    t=rotate(r.skeleton(torch.as_tensor(a,dtype=torch.float64)@r.transform.T),deg,scap).numpy()
    return (t[:,:,:3]-t[:,1:2,:3])*10

def skinned(angle,fun,*args,extra=None):
    hook=char.skeleton.register_forward_hook(lambda m,i,s:rotate(s,angle,scap if extra is None else extra))
    try:return fun(*args)
    finally:hook.remove()

@torch.no_grad()
def evaluate(q,angle,extra):
    q=q.astype('f');assert ((q>=r.lo)&(q<=r.hi)).all()
    v,t=skinned(angle,r.model,torch.tensor(source['identity'][None]),torch.tensor(q[None]),torch.zeros(1,r.model.get_num_face_expression_blendshapes()),True,extra=extra)
    t=t[0].numpy();j=t[:,:3]*10;o=j[1]
    return dict(source,v=v[0].numpy()*10-o,joints=j-o,root_translation_mm=o,params=q,spine3_counter_deg=np.array(counter),elbow_fan_deg=np.array(fan),thoracic_roll_deg=np.array(roll),thoracic_yaw_deg=np.array(yaw),scapular_deg=np.array(extra),thoracic_deg=np.array(angle)),t

def batch(u):
    a=np.tile(p,(len(u),1));a[:,free]=u;return a

def style(u):
    j=fk(batch(u));g=lambda n:j[:,ids[n]]
    rows=[(u-start[free])/np.where(free<24,.12,np.where((free<=35)&(free>=31),.007,.12))]
    def t(n,v,w):rows.append((g(n)-v)/w)
    t('l_uparm',[626,32,-15],[12,4,10]);t('r_uparm',[310,165,36],[8,5,6])
    t('c_head',[520,188,61],[7,5,9]);t('l_lowarm',[633,-142,162],[13,5,15]);t('r_lowarm',[161,8,192],[6,6,11])
    t('r_wrist',[255,-125,385],[9,7,13]);t('l_wrist',[509,-121,375],[12,6,18])
    for s in 'rl':
        for digit in ['index','thumb','pinky','middle']:
            n=s+'_'+digit+'_null';w=s+'_wrist'
            target=source['joints'][ids[n]]-source['joints'][ids[w]]
            if s=='r':target=Rotation.from_euler('y',31,degrees=True).apply(target)
            rows.append((g(n)-g(w)-target)/[12,9,12])
    rows.extend([(solve.unit(g('l_eye')-g('r_eye'))-[1,-.12,0])/.052,(solve.unit(sum(g(s+'_eye_null')-g(s+'_eye') for s in 'rl'))-[0,-.04,1])/.007])
    return np.column_stack(rows)
thorax=branch.copy()
yaw=8.
counter=-16.
upper=np.arange(len(parents))==ids["c_spine3"]
for i in range(1,len(upper)):upper[i]|=upper[parents[i]]
roll=0.
fan=34.
fore=np.arange(len(parents))==ids["r_lowarm"]
for i in range(1,len(fore)):fore[i]|=fore[parents[i]]
sys.path.insert(0,'../gauge')
import measure as gauge
contacts=[np.isin(np.arange(len(x)),gauge.IDS[k]) for k in ['l_elbow','l_hand','r_hand']]+contacts[1:]
free=free[(free>=13)&(free!=31)&(free!=32)];lo,hi=r.lo[free],r.hi[free]
