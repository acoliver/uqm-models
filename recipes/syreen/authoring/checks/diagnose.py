"""Static Commander MHR LOD1 contact, strain and articulation report (mm)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from numpy.linalg import norm

from surfaces import contact, edges

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2] / 'human-lab'
STUDY = LAB / 'pose-system/repair/model-study'
ASSETS = LAB / 'commander-mhr/runtime/assets/lod1.npz'
# Same all-face kernel as model-study/replay/measure.py, without loading a solver.
sys.path.insert(0, str(STUDY.parent))
from limb.fix import _pairs
sys.path.pop(0)


def crossings(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    return _pairs(np.asarray(v, dtype=float), f, np.ones(len(v), bool))


def region(bone: str) -> str:
    side, _, part = bone.partition('_')
    for prefix, name in [('upleg','thigh'), ('lowleg','shin'), ('uparm','upperarm'),
                         ('lowarm','forearm'), ('wrist_twist','forearm')]:
        if part.startswith(prefix):
            return f'{side}_{name}'
    if part.startswith(('wrist','pinky','ring','middle','index','thumb')):
        return f'{side}_hand'
    if part.startswith(('foot','talocrural','subtalar','transversetarsal','ball')):
        return f'{side}_foot'
    if bone in ('body_world','root') or part.startswith(('spine','clavicle')):
        return 'torso'
    return 'head_neck'


def tags(f: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(STUDY/'pymomentum/bounded/bounded.npz') as model, np.load(ASSETS) as lod:
        bones = model['joint_names']
        canonical = lod['faces']
        weights, indices = lod['skin_weights'], lod['skin_indices']
    if (count != len(weights) or f.dtype.kind not in 'iu' or
            f.shape != canonical.shape or not np.array_equal(f,canonical)):
        raise ValueError('Expected native Commander LOD1 vertex indexing and ordered faces')
    labels, columns = np.unique([region(name) for name in bones], return_inverse=True)
    mass = np.zeros((count, len(labels)))
    np.add.at(mass, (np.arange(count)[:,None], columns[indices]), weights)
    return labels[mass.argmax(1)], labels[mass[f].sum(1).argmax(1)]


def pair_key(a: str, b: str) -> str:
    return ':'.join(sorted((a,b)))


def crossing_summary(pairs, baseline, ft) -> dict:
    old = set(map(tuple,baseline))
    current = set(map(tuple,pairs))
    def counts(rows):
        return dict(Counter(pair_key(ft[a],ft[b]) for a,b in rows).most_common())
    new = sorted(current-old)
    witnesses = {}
    for a,b in new:
        witnesses.setdefault(pair_key(ft[a],ft[b]), [int(a),int(b)])
    return dict(total=len(pairs), by_region=counts(pairs), rest_total=len(old),
                new=len(new), new_by_region=counts(new), new_face_examples=witnesses)


def strain(v, rest, f, vt) -> dict:
    e = edges(f)
    def lengths(points):
        return norm(points[e[:,0]]-points[e[:,1]],axis=1)
    reference = lengths(rest)
    if (reference <= 0).any():
        raise ValueError('Zero rest edge length')
    ratio = lengths(v)/reference
    low, high = ratio < .5, ratio > 1.5
    bad = e[low | high]
    counts = Counter(pair_key(vt[a],vt[b]) for a,b in bad)
    return dict(edges=len(e), bad=len(bad), compressed=int(low.sum()), stretched=int(high.sum()),
                min=float(ratio.min()), max=float(ratio.max()), by_region=dict(counts.most_common()),
                min_edge=e[ratio.argmin()].tolist(), max_edge=e[ratio.argmax()].tolist())


def limbs(names, joints, rest_joints) -> dict:
    if names.ndim != 1 or names.dtype.kind != 'U' or len(set(names)) != len(names):
        raise ValueError('Expected unique unicode joint names')
    ids = {name:i for i,name in enumerate(names)}
    result = {}
    for side in ('l_', 'r_'):
        for hinge, chain in [('knee', ('upleg','lowleg','foot')), ('elbow', ('uparm','lowarm','wrist'))]:
            try:
                index = [ids[side+bone] for bone in chain]
            except KeyError as exc:
                raise ValueError(f'Missing MHR joint {exc}') from exc
            def measure(points):
                u, w = np.diff(points[index],axis=0)
                sizes = np.array([norm(u),norm(w)])
                if min(sizes) <= 0:
                    raise ValueError(f'Zero length segment at {side+hinge}')
                return float(np.degrees(np.arctan2(norm(np.cross(u,w)),u@w))), sizes
            bend, length = measure(joints)
            base, reference = measure(rest_joints)
            result[side+hinge] = dict(bend_deg=bend, rest_bend_deg=base, length_mm=length.tolist(),
                                      rest_mm=reference.tolist(), delta_mm=(length-reference).tolist())
    return result


def contact_rows(v, f, ft, pairs, near_mm) -> dict:
    targets = [('l_'+a,'r_'+b) for a in ('thigh','shin','foot') for b in ('thigh','shin','foot')]
    targets += [(side+part,'torso') for side in ('l_','r_') for part in ('upperarm','forearm','hand')]
    rows = {}
    for left,right in targets:
        a,b = np.flatnonzero(ft == left), np.flatnonzero(ft == right)
        # Remove two face rings on each side of a shared anatomical seam.
        # Keep all nonincident crossings, including folds within those rings.
        seam = np.intersect1d(f[a],f[b])
        full_sizes = (len(a),len(b))
        if len(seam):
            for _ in range(2):
                connected = np.isin(f,seam).any(1)
                seam = np.unique(f[connected])
                a,b = a[~connected[a]], b[~connected[b]]
        row = contact(v,f,a,b,pairs,near_mm)
        row['excluded_faces'] = [full_sizes[0]-len(a),full_sizes[1]-len(b)]
        rows[left+':'+right] = row
    return rows


def diagnose(v, rest, f, joints, rest_joints, names, near_mm=2.) -> dict:
    if not np.isfinite(near_mm) or near_mm < 0:
        raise ValueError('near_mm must be finite and nonnegative')
    def xyz(a, size, key):
        if a.shape != (size,3) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
            raise ValueError(f'Expected finite XYZ in {key}, shape ({size},3)')
        return np.ascontiguousarray(a,dtype=float)
    v, rest = xyz(v,len(v),'v'), xyz(rest,len(v),'rest')
    joints = xyz(joints,len(names),'joints')
    rest_joints = xyz(rest_joints,len(names),'rest_joints')
    measurements = limbs(names,joints,rest_joints)
    vt, ft = tags(f,len(v))
    f = np.ascontiguousarray(f,dtype=np.int64)
    ratios = strain(v,rest,f,vt)
    pairs = crossings(v,f)
    baseline = pairs if np.array_equal(v,rest) else crossings(rest,f)
    return dict(near_mm=near_mm, faces_by_region=dict(Counter(ft)), limbs=measurements,
                crossings=crossing_summary(pairs,baseline,ft), strain=ratios,
                contacts=contact_rows(v,f,ft,pairs,near_mm))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='?', type=Path, default=HERE.parent/'body/posed.npz')
    parser.add_argument('-o','--output', type=Path, help='JSON under checks/ (default: stdout)')
    parser.add_argument('--near-mm',type=float,default=2.,help='inclusive proximity band, default 2 mm')
    args = parser.parse_args(argv)
    try:
        if args.output and (not args.output.resolve().is_relative_to(HERE) or args.output.suffix != '.json'):
            parser.error('output must be a .json file within checks/')
        with np.load(args.input,allow_pickle=False) as z:
            data = {k:z[k] for k in ('v','rest','f','joints','rest_joints','names')}
        result = diagnose(**data,near_mm=args.near_mm)
        result['input'] = str(args.input)
        text = json.dumps(result,indent=2,allow_nan=False)
        if args.output:
            args.output.write_text(text+'\n')
        else:
            print(text)
    except (OSError,ValueError,KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
