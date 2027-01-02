"""One final vertical skin solve on an integrated pose, in mm."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

BED = -170.75


def seat(z):
    out = {k: a.copy() for k,a in z.items()}
    v,f = out['v'],out['f']
    h = v[:,1].astype(float)-BED
    if h.min() < -8:
        raise ValueError('penetration beyond 8 mm skin budget')
    free = h<20
    if not free.any():
        return out
    # Body load on soft tissue, strongest under the lower thorax.
    x,y,_ = out['rest'].astype(float).T
    rib = np.exp(-((x-110)/70)**2-((y-215)/45)**2)
    taper = np.clip(1-h/20,0,1)
    taper = taper*taper*(3-2*taper)
    load = (1.7+13* rib)*taper
    edges = np.vstack([f[:,[i,i-1]] for i in range(3)])
    a,b = np.unique(np.sort(edges[free[edges].any(1)],axis=1),axis=0).T
    length = np.linalg.norm(v[a].astype(float)-v[b],axis=1)
    # Elastic membrane on a compliant foundation. Increasing stiffness
    # near the boundary makes the offset fade into the fixed skin.
    weight = 14/length**2
    vertical = (h[a]-h[b])/length
    # Penalize axial strain and excessive shear, allowing broad flat patches.
    def excess(value, limit):
        return value-np.clip(value,-limit,limit)
    stiffness = 1/np.maximum(.05,taper[free])
    u = np.zeros_like(h)

    def energy(d):
        u[free] = d
        diff = u[a]-u[b]
        slope = diff/length
        axial = excess(slope*vertical,.10)
        shear = excess(slope,.34)
        penalty = 3000*(axial@axial + shear@shear)
        stress = weight*diff + 3000*(axial*vertical+shear)/length
        grad = np.bincount(a,stress,len(h))-np.bincount(b,stress,len(h))
        residual = d+load[free]
        force = stiffness*residual
        return .5*(penalty + diff@(weight*diff) + residual@force), grad[free]+force

    # The lower displacement bound is the unilateral bed constraint.
    low = np.maximum(-8,-h[free])
    sol = minimize(energy,np.maximum(low,0),jac=True,method='L-BFGS-B',
                   bounds=list(zip(low,np.full_like(low,8))),options={'ftol':1e-11})
    if not sol.success:
        raise RuntimeError(sol.message)
    v[free,1] = BED+h[free]+sol.x
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    with np.load(args.source) as z:
        result = seat(z)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream,**result)
    for path in (args.source,args.output):
        print(hashlib.sha256(path.read_bytes()).hexdigest(),path)
