"""Fixed-pose MHR studio. World units mm, positive Z towards the wide camera."""
import argparse
from contextlib import chdir
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, maximum_filter
from PIL import Image, ImageFilter
from numba import njit
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
PORT = HERE.parent/'port'
sys.path.insert(0, str(PORT))
import fit
import render as port
from render import unit, normals, raster


@lru_cache(None)
def head():
    with np.load(PORT/'talana.npz') as h:
        return dict(h)


def combine(a):
    import native
    import torch
    if 'studio_head_state' in a:
        raise ValueError('Use a native pose. This one already has the corrective.')
    m = native.model()
    names = list(m.character_torch.skeleton.joint_names)
    if not np.array_equal(names,a['names']) or not np.array_equal(m.faces.numpy(),a['f']):
        raise ValueError('Expected native MHR LOD1 ordering')
    out = dict(a)
    # Reconstruct orientations, keeping even sub-mm edits in the input surfaces.
    with torch.no_grad():
        for k,pose,j in [('rest',np.zeros(204),'rest_joints'),('v',a['params'],'joints')]:
            v,s = m(torch.tensor(a['identity'][None],dtype=torch.float32),
                    torch.tensor(pose[None],dtype=torch.float32),
                    torch.zeros(1,m.get_num_face_expression_blendshapes()),
                    apply_correctives=k=='v' and bool(a['pose_correctives']))
            state = s[0].numpy()
            xyz = state[:,:3]*10
            if not np.allclose(xyz-xyz[1],a[j],atol=.02,rtol=0):
                raise ValueError(f'{j} do not match the native controls')
            if not np.allclose(v[0].numpy()*10-xyz[1],a[k],atol=.1,rtol=0):
                raise ValueError(f'{k} does not match native pose/identity')
            out[k] = fit.apply(a[k],state,names)
            out['studio_'+('rest_' if k=='rest' else '')+'head_state'] = state[names.index('c_head')].copy()
    return out


def face_map():
    h = head()
    uv = np.zeros((int(h['count']),2))
    mask = np.zeros(len(uv))
    uv[h['ids']] = h['projected'][:,:2]
    mask[h['ids']] = fit.ramp((h['rest'][:,2]-66)/34)
    # No interpolating from the last row of mapped vertices to an implicit UV (0,0).
    mask[h['ids']] *= fit.ramp((h['rest'][:,1]-1517)/20)
    return uv,mask


panel = PchipInterpolator([-900,-650,-428,-300,-105,5,150,330,493,570],
                          [194,188,154,153,142,118,78,99,78,52])
armhole = PchipInterpolator([-60,200,365,423,515,575],[280,253,169,131,112,116])


def cut(rest):
    x,y,z = rest.T
    x = abs(x)
    # Shoulder opening narrows towards the collar, then follows the outer rib cage.
    arms = armhole(y.clip(-60,575))-x
    collar = 560-y-.12*z
    ankle = y+805-.1*z
    edge = np.minimum(np.minimum(collar,ankle),arms)
    side = panel(y.clip(-900,570))
    seam = np.minimum(abs(x-side),abs(edge-5))
    return edge,seam


def grid_mesh(x,z,y):
    i = np.arange(x.size,dtype=np.int32).reshape(x.shape)[:-1,:-1].ravel()
    w = x.shape[1]
    faces = np.r_[np.c_[i,i+w,i+1],np.c_[i+1,i+w,i+w+1]]
    return np.c_[x.ravel(),y.ravel(),z.ravel()],faces


def support(samples,console):
    # Two turned-down height fields. Fit broad pressure wells to the lower envelope,
    # then constrain against the actual triangles of each regular grid.
    if console:
        cx,cz,rx,rz,step = 354,452,548,283,4
    else:
        cx,cz,rx,rz,step = -138,44,1030,526,8
    x,z = np.meshgrid(np.arange(cx-rx-32,cx+rx+34,step),np.arange(cz-rz-32,cz+rz+34,step))
    def radius(x,z):
        n = 2.35 if console else 5.0
        return ((abs(x-cx)/rx)**n+(abs(z-cz)/rz)**n)**(1/n)
    r = radius(x,z)
    if console:
        y = -133-.37*(z-400)+.000042*(x-385)**2
        y += 61*np.exp(-((x-140)/130)**2-((z-270)/128)**2)
        y -= 56*fit.ramp((134-x)/145)*fit.ramp((540-z)/248)
        y -= 8*fit.ramp((r-.90)/.07)+395*fit.ramp((r-.968)/.14)
    else:
        y = np.interp(x,[-1200,-770,-520,-190,0,234,460,950],[-98,-57,-52,-87,-124,-72,25,75])
        y += 15*np.cos((z-40)/240) - 38*(z/550)**2
        y += 53*fit.ramp((z-178)/144)*fit.ramp((x+527)/226)*fit.ramp((-x-76)/120)
        y -= 75*fit.ramp((z-128)/200)*fit.ramp((-x-693)/125)
        y -= 26*fit.ramp((z-180)/195)*np.exp(-((x+520)/155)**2)
        y += 21*np.exp(-((x+682)/81)**2-((z-451)/103)**2)
        y -= 360*fit.ramp((z-100)/154)*fit.ramp((x+178)/182)
        y -= 56*fit.ramp((r-.82)/.18)+460*fit.ramp((r-.96)/.115)
    px,py,pz = samples.T
    u,w = (px-x.min())/step,(pz-z.min())/step
    i,j = np.floor(u).astype(int),np.floor(w).astype(int)
    ok = (i>=0)&(j>=0)&(i+1<x.shape[1])&(j+1<x.shape[0])
    i,j = i[ok],j[ok]
    a,b = u[ok]-i,w[ok]-j
    def gap():
        h = y[j,i]*np.maximum(1-a-b,0)+y[j+1,i+1]*np.maximum(a+b-1,0)
        h += y[j,i+1]*np.minimum(a,1-b)+y[j+1,i]*np.minimum(1-a,b)
        return py[ok]-h
    for size in ([28,16,9,4,0] if console else [51,28,16,8,0]):
        depth = np.zeros_like(y)
        d = np.maximum(0,1.-gap())
        for dx,dz in ((0,0),(1,0),(0,1),(1,1)):
            np.maximum.at(depth,(j+dz,i+dx),d)
        if size:
            s = size/step
            depth = gaussian_filter(maximum_filter(depth,2*round(.70*s)+1),s*.7)
        y -= depth
    dist = np.full(len(px),np.inf)
    dist[ok] = gap()
    return grid_mesh(x,z,y),dist


def stage(a):
    v,f = a['v'].astype(float),a['f']
    tri = v[f]
    samples = np.vstack([v,tri.mean(1),((tri+np.roll(tri,1,axis=1))/2).reshape(-1,3)])
    cushion,d1 = support(samples,False)
    console,d2 = support(samples,True)
    d = np.minimum(d1,d2)
    x,y,z = a['rest'].T
    patches = {'hip':(abs(y)<80)&(abs(x)<230),'back':(y>200)&(y<475)&(abs(x)<130)}
    for prefix,side in [('l',x),('r',-x)]:
        patches[prefix+'_forearm'] = (side>350)&(side<514)
        patches[prefix+'_fingers'] = side>578
        patches[prefix+'_foot'] = (side>0)&(y<-804)
        patches[prefix+'_knee'] = (side>0)&(abs(y+435)<56)
    gaps = {k:float(d[:len(v)][p].min()) for k,p in patches.items()}
    gaps['all'] = float(d.min())
    return [cushion,console],gaps


@lru_cache(None)
def portrait_texture():
    with chdir(PORT):
        rgb,coverage = port.texture()
    # Match port's masked, cleaned original, retaining the small highlights.
    return np.dstack([rgb,coverage]).astype('f')


def skin_detail(color,uv,weight,shade):
    active = weight>.001
    if not active.any(): return
    m = uv[active].astype('f')-.5
    tex = np.vstack([cv2.remap(portrait_texture(),p[:,None,:],None,cv2.INTER_LINEAR)[:,0]
                     for p in np.array_split(m,len(m)//30000+1)])
    amount = (weight[active]*tex[:,3])[:,None]
    lit = tex[:,:3]*(.93+.14*shade[active,None])
    color[active] += (lit-color[active])*amount


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path,help='fresh folder inside studio')
    parser.add_argument('--draft',action='store_true')
    parser.add_argument('--yaw',type=float,action='append',default=[])
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if HERE not in out.parents: raise ValueError('Output must be inside studio')
    out.mkdir(parents=True,exist_ok=False)
    with np.load(args.input) as source:
        a = combine(dict(source))
    np.savez_compressed(out/'posed.npz',**a)
    surfaces,gaps = stage(a)
    print('Closest vertical gaps (mm)',gaps)
    scene = prepare(a,surfaces,args.draft)
    frames = {}
    for name,angle in [('wide',0),('portrait',0)]+[(f'yaw{t:g}',t) for t in args.yaw]:
        size,cam = camera(a,name,angle)
        frames[name] = {'size':size,'camera':cam.tolist()}
        print(name,size)
        expose(scene,cam,size,1 if args.draft else 2).save(out/(name+'.png'))
    (out/'study.json').write_text(json.dumps(dict(input=str(args.input.resolve()),
        draft=args.draft,min_vertical_mm=gaps,frames=frames),indent=2)+'\n')
    print('Saved',out)


@njit(cache=True)
def visibility(p,faces,dot,w,h):
    depth = np.full((h,w),-1.e9,np.float32)
    for i,j,k in faces:
        x,y,z = p[i]
        u,v,s = p[j]
        r,t,q = p[k]
        det = (u-x)*(t-y)-(r-x)*(v-y)
        if abs(det)<1.e-10: continue
        for row in range(int(min(y,v,t)),int(max(y,v,t))+1):
            for col in range(int(min(x,u,r)),int(max(x,u,r))+1):
                a = ((col+.5-x)*(t-y)-(row+.5-y)*(r-x))/det
                b = ((row+.5-y)*(u-x)-(col+.5-x)*(v-y))/det
                if min(1-a-b,a,b)<0: continue
                depth[row,col] = max(depth[row,col],z+a*(s-z)+b*(q-z))
    clear = np.ones(len(p))
    for i in range(len(p)):
        x,y,z = p[i]
        bias = .7+1./max(.16,dot[i])
        if depth[int(y),int(x)]-z>bias: clear[i]=0
    return clear


KEY = unit(np.array([.46,.77,.77]))
KICK = unit(np.array([-.79,.72,-.48]))


def illumination(v,f,n,draft):
    # Stratified solid-angle samples of the sky, softbox and rear strip.
    layers = []
    for axis,radius,count in [(np.array([0.,0.,1.]),2.,96),(KEY,.45,45),(KICK,.32,36)]:
        if draft: count = count//4
        total = np.zeros(len(v))
        weight = np.zeros(len(v))
        side = unit(np.cross([0,1,0],axis))
        up = np.cross(axis,side)
        for j in range(count):
            c = 1-.5*radius**2*(j+.5)/count
            phi = j*2.39996323
            light = axis*c+np.sqrt(1-c*c)*(side*np.cos(phi)+up*np.sin(phi))
            right = unit(np.cross([0,1,0],light))
            p = v@np.stack([right,np.cross(light,right),light],axis=1)
            p[:,:2] *= .6 if draft else 1.02
            p[:,:2] += 2-p[:,:2].min(0)
            dot = np.maximum(n@light,0)
            clear = visibility(p,f,dot,*(p[:,:2].max(0).astype(int)+3))
            total += clear*dot
            weight += dot
        layers.append((total+.3)/(weight+.3))
    return np.array(layers).T


def prepare(a,surfaces,draft):
    verts,faces,labels = [],[],[]
    base = 0
    for label,(v,f) in enumerate([(a['v'],a['f'])]+surfaces):
        verts.append(v)
        faces.append(f+base)
        labels.append(np.full(len(f),label))
        base += len(v)
    v,f = np.vstack(verts).astype(float),np.vstack(faces)
    n = normals(v,f)
    light = illumination(v,f,n,draft)
    uv,w = face_map()
    attr = np.zeros((len(v),12),np.float32)
    attr[:,:6] = np.c_[n,light]
    attr[:,6:9] = v
    attr[:len(w),6:] = np.c_[a['rest'],uv,w]
    return v,f,np.hstack(labels),attr


def camera(a,name,angle):
    t = np.deg2rad(angle)
    rot = np.array([[np.cos(t),0,np.sin(t)],[0,-1.,0],[-np.sin(t),0,np.cos(t)]])
    if name=='portrait':
        size = (1600,2000)
        center = a['joints'][list(a['names']).index('c_head')]+[-38,4,0]
        scale = 4.42
        offset = np.array(size)/2-(center@rot)[:2]*scale
    else:
        size = (1895,830)
        scale,offset = float(a['scale']),a['offset']
        if angle:
            xy = (a['v']@rot)[:,:2]
            scale = min(scale,1740/np.ptp(xy[:,0]))
            offset = [947.5-(xy[:,0].max()+xy[:,0].min())*.5*scale,offset[1]]
    return size,np.vstack([rot*[scale,scale,1],[*offset,0]])


def backdrop(x,y):
    # Defocused pools of warm and cool light, pushed well behind the figure.
    blue = np.exp(-((x-.67)/.38)**2-((y-.23)/.54)**2)
    amber = np.exp(-((x-.12)/.16)**2-((y-.39)/.38)**2)
    return [14,12,26]+blue[...,None]*[39,60,80]+amber[...,None]*[83,45,23]


def shade(attr,label,view):
    n = unit(attr[:,:3])
    ao,key,rim = attr[:,3:6].T
    coords = attr[:,6:9]
    ao = np.clip(.12+.88*ao,0,1)
    ndv = (n@view).clip(0,1)
    front = np.maximum(n@KEY,0)
    reverse = np.maximum(n@KICK,0)
    spec = np.maximum(n@unit(KEY+view),0)
    back = np.maximum(n@unit(KICK+view),0)
    silk = (1-ndv)**3
    diffuse = (.34+.28*ndv+.55*key*front+.13*rim*reverse)*ao**.75
    glow = rim*ao**.45*(.35*reverse+.37*back**12+.51*silk*reverse)
    shine = ao*key*spec**19
    scalp = fit.ramp((coords[:,1]-690)/70)
    skin = diffuse[:,None]*[103,132,168]+(glow*(1-.52*scalp))[:,None]*[157,103,61]
    skin += (shine*(1-.61*scalp))[:,None]*[23,22,21]
    skin += ((1-front)*ao)[:,None]*[9,5,8]
    skin += (ao*silk)[:,None]*[19,30,39]
    body = label==0
    edge,line = cut(coords)
    exposed = body & (edge<0)
    skin_detail(skin,attr[:,9:11],attr[:,11],diffuse)
    albedo = np.broadcast_to([77.,32.,75.],skin.shape).copy()
    albedo[label==1] = [61,27,51]
    console = label==2
    x,y,z = coords[console].T
    r = ((abs(x-354)/548)**2.35+(abs(z-452)/283)**2.35)**(1/2.35)
    bevel = np.exp(-((r-.926)/.009)**2)
    albedo[console] = [54,48,58]+bevel[:,None]*[114,74,33]
    thread = np.maximum(np.exp(-(line/1.13)**2),.8*np.exp(-((edge-1.4)/1.2)**2))*body
    # Slightly raised piping catches a narrow highlight along the panel line.
    albedo += thread[:,None]*[135,99,56]
    albedo -= (np.exp(-((line-2.1)/.84)**2)*body)[:,None]*[12,8,10]
    velvet = albedo*diffuse[:,None]+(shine**.7)[:,None]*[28,23,34]
    velvet += glow[:,None]*[153,88,57]+(ao*silk)[:,None]*[43,27,55]
    velvet += (np.sqrt(ao)*key*spec**64*body)[:,None]*[12,9,14]
    velvet[console] += (bevel*ao[console])[:,None]*[35,23,10]
    return np.where(exposed[:,None],skin,velvet)


def expose(scene,cam,size,ss):
    v,f,labels,attr = scene
    w,h = np.array(size)*ss
    p = v@cam[:3]+cam[3]
    p[:,:2] *= ss
    z,idx,b = raster(p,f,w,h)
    del z
    rgb = np.zeros((h,w,3),np.uint8)
    rng = np.random.default_rng(810)
    for start in range(0,h,40):
        rows = slice(start,min(start+40,h))
        indices = idx[rows]
        mask = indices>=0
        y,x = np.ogrid[start:rows.stop,:w]
        strip = backdrop(x/w,y/h)
        tri = indices[mask]
        if len(tri):
            vals = np.einsum('ij,ijk->ik',b[rows][mask],attr[f[tri]])
            strip[mask] = shade(vals,labels[tri],cam[:3,2])
        grain = rng.normal(0,1.,mask.shape)*np.where(mask,2.2*ss,.78*ss)
        rgb[rows] = np.rint(strip+grain[:,:,None]).clip(0,255).astype(np.uint8)
    im = Image.fromarray(rgb)
    if ss>1:
        im = im.resize(size,Image.Resampling.LANCZOS).filter(ImageFilter.UnsharpMask(1.1,43,3))
    return im


if __name__=='__main__': main()
