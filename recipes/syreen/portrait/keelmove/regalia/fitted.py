"""Rest-mapped Syreen regalia top fitted over the retained Opal costume."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import make_interp_spline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "opal/binding/garment.npz"
BODY = ROOT / "daybreakfit/curve/day-bed.npz"
ARTIFACT = Path(__file__).resolve().parent / "fitted.npz"
REVIEW = Path(__file__).resolve().parent / "fitted.jpg"
FINISH = Path(__file__).resolve().parent / "finish.jpg"
DETAIL = Path(__file__).resolve().parent / "finish-detail.jpg"
PLUM_MATERIAL = 1
GOLD_MATERIAL = 4
MAX_FIT_MM = 24.


def load_source():
    with np.load(SOURCE, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in ("v", "f", "mat")}


@lru_cache(maxsize=1)
def _body():
    with np.load(BODY, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in ("rest", "v", "f")}


def _torso_coordinate(vertices):
    body = _body()
    _, nearest = cKDTree(body["v"]).query(vertices, k=1)
    return body["rest"][nearest]


def _components(source):
    f = source["f"]
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                       shape=(len(source["v"]),) * 2)
    _, labels = connected_components(graph, directed=False)
    return labels


def retained_face_mask(source=None):
    """Keep complete hip and arm components; discard the old chest assembly."""
    source = load_source() if source is None else source
    labels = _components(source)
    mapped = _torso_coordinate(source["v"])
    keep_component = {}
    for label in np.unique(labels):
        p = mapped[labels == label]
        center = np.median(p, axis=0)
        keep_component[int(label)] = bool(center[1] < 285. or abs(center[0]) > 180.)
    return np.array([keep_component[int(labels[face[0]])] for face in source["f"]])


def retained_components_are_whole(source, keep):
    labels = _components(source)
    return all(np.all(keep[labels[source["f"][:, 0]] == label]) or
               not np.any(keep[labels[source["f"][:, 0]] == label])
               for label in np.unique(labels))


def old_top_components_removed(source, keep):
    labels = _components(source)
    centers = {int(label): np.median(_torso_coordinate(source["v"])[labels == label], axis=0)
               for label in np.unique(labels)}
    return all(not keep[labels[source["f"][:, 0]] == label].any()
               for label, p in centers.items() if 285. <= p[1] <= 510. and abs(p[0]) < 180.)


def retained_hip_and_bracer_components(source, keep):
    labels = _components(source)
    centers = {int(label): np.median(_torso_coordinate(source["v"])[labels == label], axis=0)
               for label in np.unique(labels)}
    return all(keep[labels[source["f"][:, 0]] == label].all()
               for label, p in centers.items() if p[1] < 285. or abs(p[0]) > 180.)


def _vertex_normals(vertices, faces):
    tri = vertices[faces]
    area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(out, faces[:, corner], area)
    length = np.linalg.norm(out, axis=1)
    return out / np.maximum(length[:, None], 1e-12)


def _frame(side, y=426.):
    """Rigid local frame fitted by SVD to registered chest landmarks."""
    body = _body(); rest = np.asarray(body["rest"], float); posed = np.asarray(body["v"], float)
    surface = rest[(np.abs(rest[:, 0] - side * 56.) < 15.) &
                   (np.abs(rest[:, 1] - y) < 12.) & (rest[:, 2] > 0.), 2]
    if not len(surface):
        raise ValueError(f"no registered chest surface at y={y}")
    anchor = np.array([side * 56., y, float(np.median(surface)) + 2.])
    region = ((np.abs(rest[:, 0] - anchor[0]) < 75.) &
              (np.abs(rest[:, 1] - anchor[1]) < 85.) & (rest[:, 2] > 20.))
    ids = np.flatnonzero(region)
    if len(ids) < 6:
        raise ValueError("insufficient registered torso landmarks for rigid garment frame")
    a, b = rest[ids], posed[ids]
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a-ac).T @ (b-bc))
    fix = np.eye(3); fix[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ fix @ vt
    center = anchor @ rotation + bc - ac @ rotation
    normal = rotation @ np.array([0., 0., 1.])
    if normal[2] < 0: normal = -normal
    return center, rotation, normal


def _map_registered(point, side):
    center, rotation, _ = _frame(side, 426.)
    surface = _body()["rest"]
    local = surface[(np.abs(surface[:, 0] - side * 56.) < 15.) &
                    (np.abs(surface[:, 1] - 426.) < 12.) & (surface[:, 2] > 0.), 2]
    anchor = np.array([side * 56., 426., float(np.median(local)) + 2.])
    return center + (np.asarray(point) - anchor) @ rotation


def _closed_surface_patch():
    body = _body(); rest, posed, faces = map(np.asarray, (body["rest"], body["v"], body["f"]))
    normals = _vertex_normals(posed, faces)
    def margin(p):
        x,y,z=p; neckline=485.-74.*np.exp(-(x/76.)**2); hem=316.+.13*abs(x)
        return min(170.-abs(x),y-hem,520.-y,neckline-y,abs(z)-12.)
    vertices=[]; triangles=[]; index={}
    def vertex(bary, ids):
        r=bary@rest[ids]; key=tuple(np.round(r,4))
        if key not in index:
            p=bary@posed[ids]; n=bary@normals[ids]; n/=max(np.linalg.norm(n),1e-12)
            index[key]=len(vertices); vertices.append((p+n*2.8,p+n*.7))
        return index[key]
    for ids in faces:
        vals=[margin(p) for p in rest[ids]]
        if max(vals)<0: continue
        poly=[np.eye(3)[i] for i in range(3)]
        if min(vals)<0:
            clipped=[]
            for a,b in zip(poly,poly[1:]+poly[:1]):
                da,db=margin(a@rest[ids]),margin(b@rest[ids]); ina,inb=da>=0,db>=0
                if ina: clipped.append(a)
                if ina!=inb: clipped.append(a+da/(da-db)*(b-a))
            poly=clipped
        for j in range(1,len(poly)-1):
            tri=[vertex(q,ids) for q in (poly[0],poly[j],poly[j+1])]
            if len(set(tri))==3: triangles.append(tri)
    count=len(vertices); outer=np.array([q[0] for q in vertices]); inner=np.array([q[1] for q in vertices])
    front=np.asarray(triangles,np.int64); allv=np.vstack((outer,inner)); allf=front.tolist()
    allf.extend([[a+count,c+count,b+count] for a,b,c in front])
    edge={}
    for tri in front:
        for a,b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
            e=tuple(sorted((int(a),int(b)))); edge[e]=edge.get(e,0)+1
    for (a,b),uses in edge.items():
        if uses==1: allf.extend(([a,b,b+count],[a,b+count,a+count]))
    fs=np.asarray(allf,np.int64)
    return allv,fs,np.full(len(fs),PLUM_MATERIAL,np.uint8)


def _shell(side):
    """Parametric rigid convex cup, rolled edge and one raised spiral overlay."""
    center, rotation, normal = _frame(side,426.)
    # x/y remain rigid tangent-plane axes; all profile samples share this frame.
    nr, nt = 28, 96
    radii=np.linspace(.015,1.,nr); angles=np.arange(nt)*2*np.pi/nt
    points=[]
    for r in radii:
        for a in angles:
            x=side*54.*r*np.cos(a); y=39.*r*np.sin(a)+5.*r*np.cos(a)
            z=9.+15.*np.sqrt(max(0.,1.-r*r))
            points.append(center+np.array([x,y,z])@rotation)
    # A closed convex back sits close behind the cup rim; edge is smoothly rolled.
    points=np.asarray(points); faces=[]
    for i in range(nr-1):
        for j in range(nt):
            a=i*nt+j; b=i*nt+(j+1)%nt; c=(i+1)*nt+(j+1)%nt; d=(i+1)*nt+j
            faces.extend(((a,b,c),(a,c,d)))
    cap=len(points); points=np.vstack((points,center+np.array([0.,0.,9.])@rotation))
    faces.extend(([(j,(j+1)%nt,cap) for j in range(nt)]))
    # Reverse any inward winding against the analytic outward surface direction.
    faces=np.asarray(faces,np.int64)
    tri=points[faces]; centroid=tri.mean(axis=1)
    radial=centroid-center
    if np.mean(np.sum(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*radial,axis=1))<0:
        faces=faces[:,::-1]
    # Rolled rim torus embedded along the outer boundary.
    rim=[]
    for a in angles:
        r=1.; q=center+np.array([side*54*np.cos(a),39*np.sin(a)+5*np.cos(a),9.])@rotation
        outward=rotation@np.array([side*np.cos(a),np.sin(a),0.]); outward/=np.linalg.norm(outward)
        for b in np.arange(12)*2*np.pi/12:
            rim.append(q+2.1*(np.cos(b)*outward+np.sin(b)*normal))
    off=len(points); rimf=[]
    for j in range(nt):
        for k in range(12):
            a=off+j*12+k; b=off+j*12+(k+1)%12; c=off+((j+1)%nt)*12+(k+1)%12; d=off+((j+1)%nt)*12+k
            rimf.extend(((a,b,c),(a,c,d)))
    points=np.vstack((points,np.asarray(rim))); faces=np.vstack((faces,np.asarray(rimf)))
    # One wide spiral per cup, sampled on its analytic convex profile.
    phase=np.linspace(.12,3.0*np.pi,170); radius=np.linspace(5.,37.,len(phase)); path=[]
    for a,r in zip(phase,radius):
        x=side*54.*(r/54.)*np.cos(a); y=39.*(r/39.)*np.sin(a)+5.*(r/54.)*np.cos(a)
        z=9.+15.*np.sqrt(max(.02,1.-(r/54.)**2))+.9
        path.append(center+np.array([x,y,z])@rotation)
    spiral, sf=_sweep(np.asarray(path),2.7,rotation@np.array([1.,0.,0.]))
    offset=len(points); points=np.vstack((points,spiral)); faces=np.vstack((faces,sf+offset))
    # Cup shell/rim/overlay all remain gold; exactly one overlay path is emitted.
    return points,faces,np.full(len(faces),GOLD_MATERIAL,np.uint8)


def _sweep(path,radius,preferred):
    path=np.asarray(path,float); n=len(path); sides=12; verts=[]
    for i,p in enumerate(path):
        tangent=path[min(i+1,n-1)]-path[max(i-1,0)]; tangent/=max(np.linalg.norm(tangent),1e-12)
        across=np.cross(tangent,preferred); across/=max(np.linalg.norm(across),1e-12); up=np.cross(tangent,across)
        for a in np.arange(sides)*2*np.pi/sides: verts.append(p+radius*(np.cos(a)*across+np.sin(a)*up))
    faces=[]
    for i in range(n-1):
        for j in range(sides):
            a=i*sides+j;b=i*sides+(j+1)%sides;c=(i+1)*sides+(j+1)%sides;d=(i+1)*sides+j
            faces.extend(((a,b,c),(a,c,d)))
    return np.asarray(verts),np.asarray(faces,np.int64)


def _closest_body_track(rest_points):
    """Map rest-space semantic samples onto posed body triangles."""
    body=_body(); rest=np.asarray(body["rest"],float); posed=np.asarray(body["v"],float)
    faces=np.asarray(body["f"],np.int64); triangles=rest[faces]
    face_tree=cKDTree(triangles.mean(axis=1)); normals=_vertex_normals(posed,faces)
    _, candidates=face_tree.query(rest_points,k=48)
    tri=triangles[candidates]; a,b,c=(tri[...,i,:] for i in range(3))
    ab,ac=b-a,c-a; ap=rest_points[:,None,:]-a
    d00=np.sum(ab*ab,axis=-1); d01=np.sum(ab*ac,axis=-1); d11=np.sum(ac*ac,axis=-1)
    d20=np.sum(ap*ab,axis=-1); d21=np.sum(ap*ac,axis=-1); den=d00*d11-d01*d01
    v=(d11*d20-d01*d21)/np.maximum(den,1e-12); w=(d00*d21-d01*d20)/np.maximum(den,1e-12)
    inside=(v>=0.)&(w>=0.)&(v+w<=1.)
    plane=a+v[...,None]*ab+w[...,None]*ac
    plane_dist=np.linalg.norm(rest_points[:,None,:]-plane,axis=-1)
    edge_points=[]
    for start,end in ((a,b),(b,c),(c,a)):
        edge=end-start
        fraction=np.sum((rest_points[:,None,:]-start)*edge,axis=-1)/np.maximum(np.sum(edge*edge,axis=-1),1e-12)
        edge_points.append(start+np.clip(fraction,0.,1.)[...,None]*edge)
    edge_points=np.stack(edge_points,axis=2)
    edge_dist=np.linalg.norm(rest_points[:,None,None,:]-edge_points,axis=-1)
    edge_choice=np.argmin(edge_dist,axis=2); edge_min=np.take_along_axis(edge_dist,edge_choice[...,None],axis=2)[...,0]
    distance=np.where(inside,plane_dist,edge_min)
    closest=np.where(inside[...,None],plane,np.take_along_axis(edge_points,edge_choice[...,None,None],axis=2)[...,0,:])
    selected=np.argmin(distance,axis=1); rows=np.arange(len(rest_points))
    face_ids=candidates[rows,selected]; selected_tri=triangles[face_ids]; q=closest[rows,selected]
    aa,bb,cc=(selected_tri[:,i] for i in range(3)); ab,ac=bb-aa,cc-aa; ap=q-aa
    d00=np.sum(ab*ab,axis=1); d01=np.sum(ab*ac,axis=1); d11=np.sum(ac*ac,axis=1)
    d20=np.sum(ap*ab,axis=1); d21=np.sum(ap*ac,axis=1); den=d00*d11-d01*d01
    bv=(d11*d20-d01*d21)/np.maximum(den,1e-12); bw=(d00*d21-d01*d20)/np.maximum(den,1e-12)
    bary=np.column_stack((1.-bv-bw,bv,bw)); body_ids=faces[face_ids]
    points=np.einsum("ni,nij->nj",bary,posed[body_ids])
    surface_tri=posed[body_ids]
    surface_normals=np.cross(surface_tri[:,1]-surface_tri[:,0],surface_tri[:,2]-surface_tri[:,0])
    surface_normals/=np.maximum(np.linalg.norm(surface_normals,axis=1)[:,None],1e-12)
    surface_normals=gaussian_filter1d(surface_normals,sigma=2.0,axis=0,mode="nearest")
    surface_normals/=np.maximum(np.linalg.norm(surface_normals,axis=1)[:,None],1e-12)
    return points,surface_normals


def _straps():
    """Sweep gold bands from each cup rim along a smooth torso-offset track."""
    chunks=[]
    body=_body(); rest=np.asarray(body["rest"],float); posed=np.asarray(body["v"],float)
    normals=_vertex_normals(posed,body["f"])
    offset_surface=posed+6.4*normals
    rim_start=28*96+1
    rim_end=rim_start+96*12
    for side in (-1.,1.):
        anchors=np.array([[side*56.,465.,121.],[side*82.,468.,82.],
                          [side*98.,485.,78.],[side*110.,510.,72.],
                          [side*122.,535.,67.]])
        cup_v,_,_=_shell(side)
        rim=cup_v[rim_start:rim_end]
        distances, body_ids=cKDTree(offset_surface).query(rim,k=1)
        rim_id=int(np.argmin(distances))
        join_id=int(body_ids[rim_id])
        anchors[0]=rest[join_id]
        semantic=make_interp_spline(np.linspace(0,1,len(anchors)),anchors,k=3)(
            np.linspace(0,1,220))
        semantic=gaussian_filter1d(semantic,sigma=1.25,axis=0,mode="nearest")
        path,path_normals=_closest_body_track(semantic)
        path=gaussian_filter1d(path,sigma=20.0,axis=0,mode="nearest")+6.4*path_normals
        path[0]=offset_surface[join_id]
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        if arc[-1]<=0.:
            raise ValueError("strap surface track has zero length")
        samples=np.linspace(0.,arc[-1],110)
        path=np.column_stack([np.interp(samples,arc,path[:,axis]) for axis in range(3)])
        v,f=_sweep(path,5.2,np.array([1.,0.,0.]))
        chunks.append((v,f))
    vertices=[]; faces=[]; offset=0
    for v,f in chunks: vertices.append(v); faces.append(f+offset); offset+=len(v)
    return np.vstack(vertices),np.vstack(faces),np.full(sum(len(x) for x in faces),GOLD_MATERIAL,np.uint8)

def _point_triangle_distances(points, triangles):
    """Return exact closest distances from each point to each triangle."""
    points=np.asarray(points,float); triangles=np.asarray(triangles,float)
    a,b,c=(triangles[:,i] for i in range(3))
    ab,ac=b-a,c-a
    ap=points[:,None,:]-a[None,:,:]
    d00=np.sum(ab*ab,axis=1); d01=np.sum(ab*ac,axis=1); d11=np.sum(ac*ac,axis=1)
    d20=np.sum(ap*ab[None,:,:],axis=2); d21=np.sum(ap*ac[None,:,:],axis=2)
    den=d00*d11-d01*d01
    nondegenerate=den > np.finfo(float).eps*np.maximum(d00*d11,1.)
    safe_den=np.where(nondegenerate,den,1.)
    v=(d11[None,:]*d20-d01[None,:]*d21)/safe_den[None,:]
    w=(d00[None,:]*d21-d01[None,:]*d20)/safe_den[None,:]
    inside=nondegenerate[None,:]&(v>=0.)&(w>=0.)&(v+w<=1.)
    projection=a[None,:,:]+v[:,:,None]*ab[None,:,:]+w[:,:,None]*ac[None,:,:]
    plane_distance=np.linalg.norm(points[:,None,:]-projection,axis=2)
    distance=np.where(inside,plane_distance,np.inf)
    for start,end in ((a,b),(b,c),(c,a)):
        edge=end-start
        length2=np.sum(edge*edge,axis=1)
        fraction=np.sum((points[:,None,:]-start[None,:,:])*edge[None,:,:],axis=2)
        fraction=np.divide(fraction,length2[None,:],out=np.zeros_like(fraction),
                           where=length2[None,:]>0.)
        closest=start[None,:,:]+np.clip(fraction,0.,1.)[:,:,None]*edge[None,:,:]
        distance=np.minimum(distance,np.linalg.norm(points[:,None,:]-closest,axis=2))
    return distance




def strap_surface_measurements(mesh):
    """Measure centerline clearance to posed body triangles and both endpoints."""
    body=_body(); body_tri=np.asarray(body["v"],float)[np.asarray(body["f"],np.int64)]
    labels=_components(mesh)
    face_labels=labels[mesh["f"][:,0]]; gold=mesh["mat"]==GOLD_MATERIAL
    cup_parts=[]; strap_parts=[]
    for label in np.unique(face_labels[gold]):
        ids=np.flatnonzero(gold&(face_labels==label)); vertices=np.unique(mesh["f"][ids])
        if len(ids)==5280: cup_parts.append(mesh["v"][vertices])
        elif len(ids)==2616: strap_parts.append(mesh["v"][vertices].reshape(110,12,3).mean(axis=1))
    cups=cKDTree(np.vstack(cup_parts)); result=[]
    for center in strap_parts:
        distance=[]
        for point in center:
            distance.append(float(np.min(_point_triangle_distances(point[None,:],body_tri))))
        distance=np.asarray(distance)
        result.append({"max_clearance_mm":float(distance.max()),
                       "min_clearance_mm":float(distance.min()),
                       "cup_endpoint_mm":float(cups.query(center[0])[0]),
                       "shoulder_endpoint_mm":float(distance[-1])})
    return result




def _make():
    source=load_source(); keep=retained_face_mask(source); base_v,base_f,base_m=_closed_surface_patch()
    chunks=[(source['v'],source['f'][keep],source['mat'][keep]),(base_v,base_f,base_m),_shell(-1.),_shell(1.),_straps()]
    vertices=[];faces=[];mats=[];offset=0
    for v,f,m in chunks:
        vertices.append(np.asarray(v));faces.append(np.asarray(f,np.int64)+offset);mats.append(np.asarray(m,np.uint8));offset+=len(v)
    return {'v':np.vstack(vertices),'f':np.vstack(faces),'mat':np.concatenate(mats)}


def build():
    mesh=_make(); ARTIFACT.parent.mkdir(parents=True,exist_ok=True)
    temporary=ARTIFACT.with_name("fitted.tmp.npz")
    np.savez_compressed(temporary,**mesh)
    temporary.replace(ARTIFACT)
    return mesh


def signed_surface_distance(vertices):
    body=_body(); surface=body['v']; normals=_vertex_normals(surface,body['f'])
    dist,idx=cKDTree(surface).query(vertices,k=1)
    return np.sign(np.sum((vertices-surface[idx])*normals[idx],axis=1))*dist


def _render_review(mesh):
    from PIL import Image
    from keelmove import portrait, oral
    old=portrait._renderer; base=old(); oral.geometry('040',29)
    v=mesh['v'].astype(np.float32); f=mesh['f'].astype(np.int64); n=_vertex_normals(v,f).astype(np.float32)
    attr=np.zeros((len(v),12),np.float32);attr[:,:3]=n;attr[:,3]=.72;attr[:,6:9]=v
    renderer=dict(base);renderer.update(garment_v=v,garment_f=f,garment_lab=mesh['mat'].astype(np.int32),garment_attr=attr)
    portrait._renderer=lambda:renderer
    try:
        front=portrait.render('040',29,0.,wide=True)
        quarter=portrait.render('040',29,35.,wide=True)
    finally: portrait._renderer=old
    def rgb(image): return Image.fromarray(cv.resize(image,(972,428),interpolation=cv.INTER_AREA)).convert('RGB')
    a,b=rgb(front),rgb(quarter); a.save(FINISH,quality=94,subsampling=0)
    raw=Image.fromarray(front).convert('RGB')
    # Preserve a square, native-resolution close crop centered on the costume.
    w,h=raw.size; side=min(h,760); left=max(0,min(w-side,int(w*.69)-side//2))
    top=max(0,min(h-side,int(h*.48)-side//2))
    raw.crop((left,top,left+side,top+side)).save(DETAIL,quality=95,subsampling=0)
    sheet=Image.new('RGB',(1944,428));sheet.paste(a,(0,0));sheet.paste(b,(972,0));sheet.save(REVIEW,quality=92)
