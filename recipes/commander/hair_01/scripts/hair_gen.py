"""Strand generation for the Commander hair (pure numpy + mathutils, runs inside Blender).

Everything is expressed in ICT.head object-local space of the evaluated head at frame 1
(+Z up, face toward -Y, +X on the image-right side seen from the stage camera).
"""
import numpy as np
from mathutils import Vector, kdtree
from mathutils.bvhtree import BVHTree

PARAMS = dict(
    seed=7,
    n_guides=1500,
    n_children=46000,
    n_points=10,
)


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# Lower hairline height (head-local z) as a function of the angle phi around the vertical axis:
# 0 deg = straight ahead (forehead), 90 deg = ear, 180 deg = nape.
_PHI = np.array([0, 18, 32, 44, 54, 62, 70, 78, 105, 125, 145, 165, 180], float)
_ZL = np.array([.132, .131, .127, .118, .106, .098, .075, .060, .058, .040, .012, -.012, -.018], float)


def phi_deg(x, y):
    return np.degrees(np.arctan2(np.abs(x), -y))


def signed_d(p):
    """Metres of 'inside hair' (positive) / outside (negative) relative to the hairline."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    ph = phi_deg(x, y)
    zl = np.interp(ph, _PHI, _ZL)
    wob = 0.0030 * np.sin(0.33 * ph + 1.3) + 0.0018 * np.sin(0.93 * ph)
    d_main = z - zl - wob
    # sideburn strip in front of the ear
    deg = 0.0021
    ph_lo = 63.0 + np.clip((0.062 - z) * 110.0, 0.0, 6.0)
    ph_hi = 75.0 - np.clip((0.045 - z) * 40.0, 0.0, 1.5)
    d_sb = np.minimum.reduce([z - 0.010, (ph - ph_lo) * deg, (ph_hi - ph) * deg])
    d_sb = np.minimum(d_sb, 0.030)
    return np.maximum(d_main, d_sb)


def vertex_normals(co, tris):
    v0, v1, v2 = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(co)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn, fn


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def make_bvh(co, tris):
    return BVHTree.FromPolygons([Vector(v) for v in co.tolist()], tris.tolist())


def push_out(bvh, pts, clear):
    """Project points that are inside / too close to the head surface back out."""
    out = pts.copy()
    flat = out.reshape(-1, 3)
    cl = np.broadcast_to(np.asarray(clear, float), pts.shape[:-1]).reshape(-1)
    moved = 0
    for i in range(len(flat)):
        loc, nrm, idx, dist = bvh.find_nearest(Vector(flat[i]))
        if loc is None:
            continue
        sgn = (Vector(flat[i]) - loc).dot(nrm)
        if sgn < cl[i]:
            flat[i] = np.array(loc + nrm * cl[i])
            moved += 1
    return out, moved


def sample_roots(co, tris, vn, n, rng, density_fn):
    v0, v1, v2 = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    cen = (v0 + v1 + v2) / 3
    w = area * (signed_d(cen) > -0.020)
    w /= w.sum()
    roots, norms = [], []
    got = 0
    while got < n:
        m = int(n * 1.6) + 1000
        t = rng.choice(len(tris), size=m, p=w)
        r1, r2 = rng.random(m), rng.random(m)
        flip = r1 + r2 > 1
        r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
        b = np.stack([1 - r1 - r2, r1, r2], 1)
        idx = tris[t]
        p = (co[idx] * b[..., None]).sum(1)
        nn = normalize((vn[idx] * b[..., None]).sum(1))
        keep = rng.random(m) < density_fn(p)
        roots.append(p[keep]); norms.append(nn[keep]); got += keep.sum()
    return np.concatenate(roots)[:n], np.concatenate(norms)[:n]


def density(p):
    d = signed_d(p)
    wisp_zone = 1 - smooth(phi_deg(p[..., 0], p[..., 1]), 44, 56)   # forehead hairline only
    return 0.85 * smooth(d, -0.004, 0.011) + 0.15 * smooth(d, -0.016, -0.004) * wisp_zone


def comb_fields(p, n):
    """Returns (elevation angle, comb direction on surface, tip direction, length, s_top) per root."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    d = signed_d(p)
    s_top = smooth(z, 0.105, 0.158) * (1 - 0.85 * smooth(np.abs(x), 0.050, 0.088))
    f_front = smooth(y, -0.02, -0.095)
    f_back = smooth(y, 0.01, 0.075)
    a = np.radians(7 + 40 * s_top + 10 * f_front * s_top - 14 * f_back * s_top)
    b_side = np.array([0.0, 0.55, -0.83])
    sweep = 0.50 * np.sin(52 * x + 17 * y + 1.0) + 0.30 * np.cos(38 * y - 9 * x) - 0.12
    b_top = np.stack([sweep, np.ones_like(x), np.full_like(x, 0.10)], 1)
    b = normalize(b_side[None] * (1 - s_top[:, None]) + b_top * s_top[:, None])
    b = b + np.stack([np.sign(x) * 0.18 * (1 - s_top) + np.clip(x * 4.0, -0.4, 0.4) * s_top,
                      np.zeros_like(x), np.zeros_like(x)], 1)
    b = normalize(b - n * (b * n).sum(1, keepdims=True))
    d_tip_top = normalize(np.stack([0.55 * sweep, np.full_like(x, 0.62), np.full_like(x, 0.78)], 1))
    d_tip_side = normalize(b * 0.96 + n * 0.10)
    d_tip = normalize(d_tip_side * (1 - s_top[:, None]) + d_tip_top * s_top[:, None])
    l_side = 0.0045 + 0.0085 * smooth(d, 0.0, 0.050)
    l_top = 0.028 + 0.013 * f_front - 0.004 * f_back
    L = l_side * (1 - s_top) + l_top * s_top
    L = L * (0.28 + 0.72 * smooth(d, -0.006, 0.022))
    return a, b, d_tip, L, s_top


def grow_guides(roots, norms, bvh, rng, N):
    G = len(roots)
    a, b, d_tip, L, s_top = comb_fields(roots, norms)
    dir0 = normalize(b * np.cos(a)[:, None] + norms * np.sin(a)[:, None])
    # per-guide rotation about the normal (tousling) and a noise vector blended in toward the tips
    ang = rng.normal(0, 0.28, G) * (0.45 + 0.8 * s_top)
    ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
    dir0 = normalize(dir0 * ca + np.cross(norms, dir0) * sa)
    noise = normalize(rng.normal(size=(G, 3))) * (0.12 + 0.62 * s_top)[:, None]
    L = L * rng.uniform(0.82, 1.18, G)
    pts = np.zeros((G, N, 3))
    pts[:, 0] = roots
    step = L / (N - 1)
    cur = roots.copy()
    for i in range(1, N):
        s = i / (N - 1)
        w = s ** 1.4
        dr = normalize(dir0 * (1 - w) + d_tip * w)
        dr = normalize(dr + noise * (s ** 1.2))
        nxt = cur + dr * step[:, None]
        # keep the strand above the head surface as it grows
        for g in range(G):
            loc, nrm, idx, dist = bvh.find_nearest(Vector(nxt[g]))
            sg = (Vector(nxt[g]) - loc).dot(nrm)
            c = 0.0009 + 0.00008 * i
            if sg < c:
                nxt[g] = np.array(loc + nrm * c)
        pts[:, i] = nxt
        cur = nxt
    return pts


def build(co, tris):
    P = PARAMS
    rng = np.random.default_rng(P['seed'])
    N = P['n_points']
    vn, _ = vertex_normals(co, tris)
    cen = np.array([0.0, 0.0, 0.07])
    sc = co[:, 2] > 0.09
    frac = ((vn[sc] * (co[sc] - cen)).sum(1) > 0).mean()
    print('outward-normal fraction on scalp', frac, flush=True)
    if frac < 0.5:
        vn = -vn
    bvh = make_bvh(co, tris)
    g_roots, g_norms = sample_roots(co, tris, vn, P['n_guides'], rng, density)
    guides = grow_guides(g_roots, g_norms, bvh, rng, N)
    rel = guides - g_roots[:, None, :]
    kd = kdtree.KDTree(len(g_roots))
    for i, r in enumerate(g_roots):
        kd.insert(Vector(r), i)
    kd.balance()
    c_roots, c_norms = sample_roots(co, tris, vn, P['n_children'], rng, density)
    M = len(c_roots)
    k = 3
    nb = np.zeros((M, k), int); wt = np.zeros((M, k))
    for i in range(M):
        res = kd.find_n(Vector(c_roots[i]), k)
        for j, (_, gi, dist) in enumerate(res):
            nb[i, j] = gi; wt[i, j] = 1.0 / (dist + 0.003)
    wt /= wt.sum(1, keepdims=True)
    shape = (rel[nb] * wt[..., None, None]).sum(1)          # (M,N,3)
    nearest = rel[nb[:, 0]]
    s = np.linspace(0, 1, N)[None, :, None]
    clump = rng.uniform(0.35, 0.85, (M, 1, 1)) * (s ** 1.0)
    shape = shape * (1 - clump) + nearest * clump
    # per-child variation: length scale, small noise growing toward the tip
    lens = rng.uniform(0.85, 1.12, (M, 1, 1))
    shape = shape * lens
    jit = rng.normal(0, 1, (M, N, 3)) * 0.0007 * (s ** 1.3)

    jit[:, 0] = 0
    # ~7% flyaways
    fly = rng.random(M) < 0.035
    jit[fly] += rng.normal(0, 1, (fly.sum(), N, 3)) * 0.0045 * (s ** 1.5)
    # follow the child's own surface normal at the root: rotate guide-relative shape slightly
    pts = c_roots[:, None, :] + shape + jit
    clear = (0.0006 + 0.00006 * np.arange(N))[None, :].repeat(M, 0)
    pts, moved = push_out(bvh, pts, clear)
    print('children', M, 'collision-adjusted points', moved, flush=True)
    # radius (m): thin tips
    rad = (0.00027 * (1 - 0.75 * s[..., 0] ** 1.1))[:, :]
    rad = rad * rng.uniform(0.85, 1.25, (M, 1))
    return pts.astype(np.float32), rad.astype(np.float32), c_roots.astype(np.float32), guides.astype(np.float32)
