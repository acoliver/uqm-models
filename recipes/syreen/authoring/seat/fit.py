"""Static leg fit with native MHR correctives. World units are mm."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import subprocess

import numpy as np
from numpy.linalg import norm
from scipy.optimize import minimize
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'ik'))
import solve
import diagnose
import surfaces
from refine import skin_samples

FREE = np.r_[50:57,59:66]


def dot(a,b):
    return np.einsum('...i,...i->...',a,b)


def closest(p,t):
    """Closest point on each matched triangle. Local orientation, not containment."""
    e = t[:,[1,2,0]]-t
    n = solve.unit(np.cross(e[:,0],e[:,1]))
    h = dot(p-t[:,0],n)
    q = p-h[:,None]*n
    rel = p[:,None]-t
    outside = (dot(np.cross(e,rel),n[:,None])<0).any(1)
    w = np.clip(dot(e,rel)/np.maximum(dot(e,e),1e-12),0,1)
    b = t+e*w[:,:,None]
    k = norm(p[:,None]-b,axis=-1).argmin(1)
    q[outside] = b[outside,k[outside]]
    return q, np.where(h<0,-1,1)*norm(p-q,axis=-1)


def sat(a,b):
    """Signed separating-axis margins for nonincident folding triangles."""
    def axes(t):
        e = t[...,[1,2,0],:]-t
        return e,np.cross(e[...,0,:],e[...,1,:])[...,None,:]
    u,n = axes(a)
    w,m = axes(b)
    cross = np.cross(u[...,None,:],w[...,None,:,:]).reshape(*u.shape[:-2],9,3)
    axis = solve.unit(np.concatenate((n,m,cross),axis=-2))
    x,y = (t@axis.swapaxes(-1,-2) for t in (a,b))
    return np.maximum(x.min(-2)-y.max(-2),y.min(-2)-x.max(-2)).max(-1)


def near_pairs(t,margin):
    lo,hi = t.min(1),t.max(1)
    mid = (lo+hi)*.5
    r = norm(mid-lo,axis=1)
    a,b = cKDTree(mid).query_pairs(2*r.max()+margin,output_type='ndarray').T
    keep = norm(mid[a]-mid[b],axis=1)<r[a]+r[b]+margin
    a,b = a[keep],b[keep]
    keep = (lo[a]<hi[b]+margin).all(1)&(lo[b]<hi[a]+margin).all(1)
    return a[keep],b[keep]


class Fit:
    def __init__(self,rig,z):
        self.rig,self.z = rig,z
        self.p = z['params'].astype(float)
        self.lo,self.hi = rig.lo[FREE].copy(),rig.hi[FREE].copy()
        self.lo[[3,10]] = [.85,.5]
        self.hi[[3,10]] = [1.34,1.3]
        self.cam = np.r_[z['scale'],z['offset']]
        self.idx = [rig.ids[s+'_'+k] for s in 'rl' for k in ('lowleg','foot','ball')]
        self.f = rig.faces.astype(np.int64)
        self.vt,self.ft = diagnose.tags(self.f,len(z['v']))
        rest = z['rest']
        mid = rest[self.f].mean(1)
        self.fold = self.f[(norm(mid-[0,-95,28],axis=1)<105) | (norm(mid-[-132,-435,-65],axis=1)<86)]
        self.legs = [self.f[np.isin(self.ft,[s+k for k in ('thigh','shin','foot')])] for s in ['r_','l_']]
        self.patches = []
        for s,o in [('r_','l_'),('l_','r_')]:
            for part in ('thigh','shin','foot'):
                ids = np.unique(self.f[self.ft==s+part])
                target = self.f[self.ft==o+'thigh'] if part=='thigh' else self.f[np.isin(self.ft,[o+'shin',o+'foot'])]
                self.patches.append((ids,target))

    def style(self,p,j):
        u = np.concatenate((solve.project(j,self.cam),j[...,2:]),axis=-1)
        k,a,b,l,h,t = u.transpose(1,0,2)
        return np.column_stack([(p[:,FREE]-self.p[FREE])/np.tile([.4,.36,.45,.36,.27,.35,.19],2),
                 (k-[790,578,410])/[18,15,70],(a-[380,542,280])/[42,16,100],
                 (k-l-[75,-62,100])/[58,48,80],(a-h-[95,-58,18])/[42,22,48],
                 (b-a-[-94,44,109])/13,(t-h-[-94,44,109])/14,
                 (k[:,1]-a[:,1]-52)/11,(l[:,1]-h[:,1]-38)/37])

    def update(self,x,radius,verbose=False):
        p = self.p.copy()
        p[FREE] = x
        v,j,_ = self.rig.native(p,self.z['identity'],True)
        v = v.astype(float)
        rows,groups = [],[]
        for i,(ids,f) in enumerate(self.patches):
            t = v[f]
            # An upper bound from triangle centers culls distant source points.
            bound = cKDTree(t.mean(1)).query(v[ids])[0]
            ids = ids[bound<max(52.,bound.min()+55.)]
            d,n = surfaces._nearest(v[ids],t,t.min(1),t.max(1))
            use = d<8
            group = np.zeros(len(ids),bool)
            if i<3:
                ankle = norm(v[ids]-j[self.idx[1]],axis=1)
                eligible = [np.ones(len(ids),bool),ankle>150,ankle<80][i]
                if i==1:
                    eligible &= np.isin(f[n,0],self.patches[4][0])
                k = np.where(eligible,d,np.inf).argsort()[:[3,7,5][i]]
                group[k] = True
                use |= group
            rows.append(np.column_stack((ids[use],f[n[use]])))
            groups.extend(np.where(group[use],i,-1))
        rows = np.concatenate(rows)
        groups = np.array(groups)
        u,w = near_pairs(v[self.fold],1.2)
        keep = ~(self.fold[u,:,None]==self.fold[w,None,:]).any((1,2))
        a,b = self.fold[u[keep]],self.fold[w[keep]]
        keep = sat(v[a],v[b])<.65
        a,b = a[keep],b[keep]
        # Guard edge-interior minima missed by vertex sampling.
        nr = len(a)
        left,right = self.legs
        t,h = v[left],v[right]
        low,high = t.min(1),t.max(1)
        lo,hi = h.min(1),h.max(1)
        i,k = cKDTree(t.mean(1)).sparse_distance_matrix(cKDTree(h.mean(1)),38.,output_type='coo_matrix').nonzero()
        keep = (low[i]<hi[k]+1.2).all(1)&(lo[k]<high[i]+1.2).all(1)
        i,k = i[keep],k[keep]
        keep = sat(t[i],h[k])<1.2
        a = np.vstack([a,left[i[keep]]])
        b = np.vstack([b,right[k[keep]]])
        ids,local = np.unique(np.r_[rows.ravel(),a.ravel(),b.ravel()],return_inverse=True)
        r = local[:rows.size].reshape(rows.shape)
        fa,fb = local[rows.size:].reshape(2,-1,3)
        step = np.where(x+.0008<=self.hi,.0008,-.0008)
        probes = np.tile(p,(len(x)+1,1))
        probes[1+np.arange(len(x)),FREE] += step
        pos = skin_samples(self.rig,probes,self.z['identity'],ids).astype(float)
        np.testing.assert_allclose(pos[0],v[ids],atol=.003,rtol=0)
        q,d = closest(v[rows[:,0]],v[rows[:,1:]])
        # Differentiate the witness direction, keeping vertex and face IDs fixed.
        pts = pos[:,r[:,0]].reshape(-1,3)
        other = pos[:,r[:,1:]].reshape(-1,3,3)
        match,_ = closest(pts,other)
        direction = solve.unit(v[rows[:,0]]-q)*np.sign(d)[:,None]
        sep = dot((pts-match).reshape(len(pos),-1,3),direction)
        fold = sat(pos[:,fa],pos[:,fb])
        style = self.style(probes,self.rig.fk(probes)[:,self.idx])
        def jac(y): return ((y[1:]-y[0])/step[:,None]).T
        D,F,S = map(jac,(sep,fold,style))
        goal = groups>=0
        stats = [np.sort(d[groups==i]) for i in range(3)]
        if verbose:
            print('gaps',*[np.round(s[[0,2,-1]],2) for s in stats], 'min',round(min(d),3),round(fold[0].min(initial=1),3),'knee',solve.project(j[self.idx[:1]],self.cam).round(1),'style',round(norm(style[0]),2),flush=True)
        # Linearized least squares, with separate hard clearance inequalities.
        scale = np.choose(groups[goal],[.63,1.05,1.05])
        J = np.vstack((S,D[goal]/scale[:,None],np.eye(len(x))*10))
        y = np.r_[style[0],(d[goal]-.25)/scale,np.zeros(len(x))]
        A = np.vstack((D,F))
        rhs = np.r_[.16-d,np.where(np.arange(len(a))<nr,.035,.095)-fold[0]]
        J,A = J/100,A/100
        bounds = list(zip(100*np.maximum(self.lo-x,-radius),100*np.minimum(self.hi-x,radius)))
        def objective(h):
            err = J@h+y
            excess = np.maximum(0.,d[goal]+D[goal]@h/100-1.87)
            return (.5*(err@err+240*excess@excess),
                    err@J+2.4*excess@D[goal])
        res = minimize(objective,np.zeros(len(x)),jac=True,bounds=bounds,method='SLSQP',
                       constraints=dict(type='ineq',fun=lambda h:A@h-rhs,jac=lambda h:A),options={'maxiter':80,'ftol':1e-7})
        if verbose and not res.success: print(res.message, np.min(A@res.x-rhs))
        return np.clip(x+res.x/100,self.lo,self.hi),stats,fold[0].min(initial=1),min(d),norm(style[0])


# Calibrated reference in absolute MHR radians. Refit on each actual identity.
SEED = np.array([-.2829,.0168,-.6657,1.0521,.0241,-.4488,-.2286,
                  .5427,.4313,-.5024,.684,.1177,.1968,-.1015])


def patches(fit, v, j):
    v = v.astype(float)
    a,b,c = v[fit.f.T]
    normal = np.zeros_like(v)
    area = np.cross(b-a,c-a)
    for col in fit.f.T:
        np.add.at(normal,col,area)
    normal = solve.unit(normal)
    result = {}
    for part,tag,target in [('thigh','thigh',['l_thigh']),('shin','shin',['l_shin']),
                            ('ankle','foot',['l_shin','l_foot'])]:
        ids = np.unique(fit.f[fit.ft=='r_'+tag])
        distance = norm(v[ids]-j[fit.idx[1]],axis=1)
        if part=='shin': ids = ids[distance>145]
        if part=='ankle': ids = ids[distance<83]
        faces = np.flatnonzero(np.isin(fit.ft,target))
        t = v[fit.f[faces]]
        d,n = surfaces._nearest(v[ids],t,t.min(1),t.max(1))
        near = d<=2
        src,dst = ids[near],faces[n[near]]
        dots = dot(normal[src],solve.unit(area[dst]))
        result[part] = dict(vertex_to_triangle_min_mm=float(min(d)),tested=len(ids),near=len(src),
                            source_ids=src.tolist(),target_faces=dst.tolist(),
                            gap_mm=d[near].tolist(),normal_dot=dots.tolist(),
                            opposing=int((dots<-.7).sum()),
                            mean_target_normal=solve.unit(area[dst]).mean(0).tolist() if len(dst) else None)
    return result


def candidate(fit):
    x = SEED.copy()
    shortlist = []
    for i in range(24):
        y,stats,margin,clear,style = fit.update(x,max(.0008,.026*.83**i))
        if min(margin,clear)>0 and all(s[2]<=2 for s in stats):
            shortlist.append((style+.08*sum(s.mean() for s in stats),i,x))
        x = y
    for _,i,x in sorted(shortlist):
        p = fit.z['params'].copy()
        p[FREE] = x
        v,j,root = fit.rig.native(p,fit.z['identity'],True)
        info = patches(fit,v,j)
        if any(row['opposing']<3 for row in info.values()):
            continue
        hits = diagnose.crossings(v,fit.f)
        if len(hits) and (fit.ft[hits]!='head_neck').any():
            continue
        return dict(fit.z,params=p,v=v,joints=j,root_translation_mm=root),i
    raise RuntimeError('No verified three-patch solution for this input')


def run_checks(path):
    # The stock launcher hardcodes its cache relative to $0. Invoke it by a
    # temporary symlink so all of its writable paths stay inside seat/.
    with tempfile.TemporaryDirectory(dir=HERE/'.work') as tmp:
        base = Path(tmp)
        check = base/'a/b/checks'
        check.mkdir(parents=True)
        (base/'human-lab').symlink_to(HERE.parents[2]/'human-lab',target_is_directory=True)
        for file in ('run','diagnose.py','surfaces.py'):
            (check/file).symlink_to(HERE.parent/'checks'/file)
        text = subprocess.check_output([check/'run',path],text=True)
    return json.loads(text)


def render(fit, v, out):
    from PIL import Image
    from preview import render as raster
    def frame(v,cam,w,h):
        pos = v.astype(float)
        a,b,c = pos[fit.f.T]
        normal = np.zeros_like(pos)
        for col in fit.f.T:
            np.add.at(normal,col,np.cross(b-a,c-a))
        normal = solve.unit(normal)
        light = .41+.74*np.maximum(0,normal@[-.36,.71,.60])+.23*np.maximum(0,normal@[.96,.2,-.12])
        fabric = light[:,None]*[67.,111.,149.]
        pos[:,:2] = 2*solve.project(pos,cam)
        img = Image.fromarray(raster(pos,fit.f,fabric,w*2,h*2))
        return img.resize((w,h),Image.Resampling.LANCZOS)
    frame(v,fit.cam,1895,830).save(out/'preview.png')
    # Front and depth comparisons, source on left. Rotate camera about X.
    sheet = Image.new('RGB',(1800,1260))
    for row,deg in enumerate([0,-55,90]):
        c,s = np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
        for col,mesh in enumerate((fit.z['v'],v)):
            p = mesh@np.array([[1,0,0],[0,c,s],[0,-s,c]])
            cam = np.array([.81,797,[200,345,90][row]])
            sheet.paste(frame(p,cam,900,420),(900*col,420*row))
    sheet.save(out/'views.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE.parent/'ik/fitted/posed.npz')
    parser.add_argument('--out',type=Path,default=Path('.'),help='relative to seat/')
    args = parser.parse_args()
    out = (HERE/args.out).resolve()
    if not out.is_relative_to(HERE) or out.is_relative_to(HERE/'.work'):
        parser.error('Output must stay in seat/ and outside the scratch directory')
    with np.load(args.input,allow_pickle=False) as archive:
        z = dict(archive)
    rig = solve.Rig()
    for k,a in [('parameter_names',rig.controls),('names',rig.names),('f',rig.faces)]:
        np.testing.assert_array_equal(z[k],a)
    if not z['pose_correctives'] or not np.isfinite(z['params']).all() or not np.isfinite(z['identity']).all():
        parser.error('Expected finite, corrected native IK input')
    v,j,root = rig.native(z['params'],z['identity'],True)
    rest,rj,_ = rig.native(np.zeros(204),z['identity'],False)
    for key,value in zip(('v','joints','root_translation_mm','rest','rest_joints'),(v,j,root,rest,rj)):
        np.testing.assert_allclose(z[key],value,atol=.003,rtol=0)
    fit = Fit(rig,z)
    result,iteration = candidate(fit)
    with tempfile.TemporaryDirectory(dir=HERE/'.work') as tmp:
        stage = Path(tmp)
        path = stage/'posed.npz'
        np.savez_compressed(path,**result)
        with np.load(path,allow_pickle=False) as file:
            data = dict(file)
        for key in z:
            assert (data[key].shape,data[key].dtype)==(z[key].shape,z[key].dtype)
        v,j,root = rig.native(data['params'],data['identity'],True)
        for k,a in zip(('v','joints','root_translation_mm'),(v,j,root)):
            np.testing.assert_array_equal(data[k],a)
        fixed = [i for i,name in enumerate(rig.names) if not diagnose.region(name).endswith(('foot','shin','thigh'))]
        np.testing.assert_array_equal(j[fixed],z['joints'][fixed])
        checks = run_checks(path)
        checks['input'] = str(out/'posed.npz')
        if checks['crossings']['new'] or any(row[k]['inside'] for key,row in checks['contacts'].items()
                if ':r_' in key for k in ('a_to_b','b_to_a')):
            raise RuntimeError('Saved artifact failed crossing or burial checks')
        uv = solve.project(j[fit.idx],fit.cam)
        diff = uv[0]-[790,570]
        report = dict(source=str(args.input.resolve()),iteration=iteration,
                      controls_rad_before_after={str(rig.controls[k]):[float(z['params'][k]),float(data['params'][k])] for k in FREE},
                      fixed_joints=len(fixed),max_fixed_joint_change_mm=float(norm(j[fixed]-z['joints'][fixed],axis=1).max()),
                      uv_px_depth_mm=dict(zip(rig.names[fit.idx],np.c_[uv,j[fit.idx,2]].tolist())),
                      knee_offset_px=diff.tolist(),knee_within_45px=bool(norm(diff)<45),
                      before=patches(fit,z['v'],z['joints']),after=patches(fit,v,j))
        for name,info in [('checks',checks),('measurements',report)]:
            (stage/(name+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        render(fit,v,stage)
        out.mkdir(parents=True,exist_ok=True)
        for file in stage.iterdir():
            file.replace(out/file.name)
        print(out,'new crossings',checks['crossings']['new'],'near', {k:r['near'] for k,r in report['after'].items()})


if __name__=='__main__':
    main()
