"""Static patch geometry. Bounding boxes only prune; measurements use the skin."""
import numpy as np
from numba import njit


def edges(f: np.ndarray) -> np.ndarray:
    e = np.column_stack((f.ravel(), f[:, [1, 2, 0]].ravel()))
    return np.unique(np.sort(e, axis=1), axis=0)


@njit(cache=True)
def _nearest(points, triangles, low, high):
    distances = np.full(len(points), np.inf)
    faces = np.full(len(points), -1)
    for i, p in enumerate(points):
        best = np.inf
        for j, t in enumerate(triangles):
            bound = 0.
            for k in range(3):
                d = max(low[j,k]-p[k], p[k]-high[j,k], 0.)
                bound += d*d
            if bound >= best:
                continue
            u, v, w = t[1]-t[0], t[2]-t[0], p-t[0]
            uu, vv, uv = np.dot(u,u), np.dot(v,v), np.dot(u,v)
            wu, wv = np.dot(w,u), np.dot(w,v)
            det = uu*vv-uv*uv
            a, b = wu*vv-wv*uv, wv*uu-wu*uv
            if det > 0 and a >= 0 and b >= 0 and a+b <= det:
                delta = w - (a/det)*u - (b/det)*v
                sq = np.dot(delta,delta)
            else:
                sq = np.inf
                for k in range(3):
                    line = t[(k+1)%3]-t[k]
                    offset = p-t[k]
                    length2 = np.dot(line,line)
                    if length2 > 0:
                        s = min(1., max(0., np.dot(offset,line)/length2))
                        offset -= s*line
                    sq = min(sq, np.dot(offset,offset))
            if sq < best:
                best, faces[i] = sq, j
        distances[i] = np.sqrt(best)
    return distances, faces


@njit(cache=True)
def _edge_gap(left, right, lo, hi, bound):
    # Endpoint minima are already covered by the two vertex/triangle passes.
    best = bound*bound
    pair = (-1, -1)
    for i, e in enumerate(left):
        u = e[1]-e[0]
        elo, ehi = np.minimum(e[0],e[1]), np.maximum(e[0],e[1])
        for j, h in enumerate(right):
            lower = 0.
            for k in range(3):
                d = max(lo[j,k]-ehi[k], elo[k]-hi[j,k], 0.)
                lower += d*d
                if lower >= best:
                    break
            if lower >= best:
                continue
            v, w = h[1]-h[0], h[0]-e[0]
            n = np.cross(u,v)
            det = np.dot(n,n)
            if det == 0:
                continue
            a = np.dot(np.cross(w,v),n)/det
            b = np.dot(np.cross(w,u),n)/det
            if 0 < a < 1 and 0 < b < 1:
                delta = w+b*v-a*u
                sq = np.dot(delta,delta)
                if sq < best:
                    best, pair = sq, (i,j)
    return np.sqrt(best), pair


@njit(cache=True)
def _parity(points, triangles, low, high):
    # Intersect the entire line through p parallel to Z. Require odd parity
    # on BOTH half-lines. Discard rays hitting triangle edges or vertices.
    votes = np.zeros(len(points), np.int32)
    for i, p in enumerate(points):
        plus = minus = 0
        for j, t in enumerate(triangles):
            if (p[0] < low[j,0] or p[0] > high[j,0] or
                    p[1] < low[j,1] or p[1] > high[j,1]):
                continue
            x, y = p[0]-t[0,0], p[1]-t[0,1]
            ux, uy = t[1,0]-t[0,0], t[1,1]-t[0,1]
            vx, vy = t[2,0]-t[0,0], t[2,1]-t[0,1]
            det = ux*vy-uy*vx
            if det == 0:
                continue
            a, b = (x*vy-y*vx)/det, (ux*y-uy*x)/det
            margin = min(a,b,1-a-b)
            if margin < -1.e-12:
                continue
            if margin <= 1.e-12:
                plus = minus = 0
                break
            z = (1-a-b)*t[0,2] + a*t[1,2] + b*t[2,2]
            plus += z > p[2]
            minus += z < p[2]
        votes[i] = (plus%2)*(minus%2)
    return votes


def directional(v, f, source, target, near_mm):
    ids = np.unique(f[source])
    p, t = v[ids], v[f[target]]
    dist, nearest = _nearest(p, t, t.min(1), t.max(1))
    votes = np.zeros(len(p), dtype=int)
    # A point bracketed in both directions must lie in the patch AABB.
    active = (dist > 0) & ((p >= t.min((0,1))) & (p <= t.max((0,1)))).all(1)
    if active.any():
        for axis in range(3):
            # Three slightly oblique directions avoid axial grid degeneracies.
            shear = np.roll(np.array([[1.,0,0],[0,1.,0],[.137,-.213,1.]]), axis, axis=0)
            q = t @ shear
            votes[active] += _parity(p[active] @ shear, q, q.min(1), q.max(1))
    inside = votes >= 2
    nearest_i = dist.argmin()
    row = dict(vertices=len(ids), near=int((dist <= near_mm).sum()),
               inside=int(inside.sum()), one_vote=int((votes == 1).sum()), depth_mm=0.)
    if inside.any():
        i = np.where(inside, dist, -1).argmax()
        row.update(depth_mm=float(dist[i]), deepest_vertex=int(ids[i]),
                   target_face=int(target[nearest[i]]))
    return row, float(dist[nearest_i]), [int(ids[nearest_i]), int(target[nearest[nearest_i]])]


def contact(v, f, a, b, pairs, near_mm):
    """Measure disjoint anatomical patches. `pairs` is the full strict hit list."""
    v = np.asarray(v, dtype=float)
    a, b = np.asarray(a), np.asarray(b)
    if not len(a) or not len(b) or np.intersect1d(f[a], f[b]).size:
        raise ValueError('Expected nonempty patches without a shared connection')
    i, j = np.asarray(pairs, dtype=int).reshape(-1,2).T
    hits = (np.isin(i,a) & np.isin(j,b)) | (np.isin(j,a) & np.isin(i,b))
    ab, da, wa = directional(v,f,a,b,near_mm)
    ba, db, wb = directional(v,f,b,a,near_mm)
    if hits.any():
        k = hits.argmax()
        gap, witness = 0., {'crossing_faces':[int(i[k]),int(j[k])]}
    else:
        ea, eb = edges(f[a]), edges(f[b])
        t = v[eb]
        gap, (x,y) = _edge_gap(v[ea],t,t.min(1),t.max(1),min(da,db))
        if x >= 0:
            witness = {'edges':[ea[x].tolist(),eb[y].tolist()]}
        else:
            witness = {'a_vertex_b_face':wa} if da <= db else {'b_vertex_a_face':wb}
    return dict(gap_mm=gap, closest=witness, crossings=int(hits.sum()), a_to_b=ab, b_to_a=ba)
