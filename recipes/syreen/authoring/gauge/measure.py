"""LOD1 skin minima (world mm), signed Y above low hip, zero-based vertex IDs.
Depth is +Z. Pitch is elevation above XZ. Bends are turns (straight = 0).
Run from reef: bash gauge/run gauge/measure.py PATH.npz [PATH.npz ...]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from numpy.linalg import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'checks'))
import diagnose
import surfaces

# Only canonical rest data: integrated head edits cannot change patch membership.
with np.load(ROOT/'bend/posed.npz') as base:
    F, REST = base['f'], base['rest']
    RJ = dict(zip(base['names'], base['rest_joints']))
VT, FT = diagnose.tags(F, len(REST))


def patches():
    centers = REST[F].mean(1)
    x, y, _ = centers.T
    torso = (FT == 'torso') & (VT[F] == 'torso').all(1) & (x > 0)
    masks = dict(hip=(x > 0) & (abs(y) < 70) & np.isin(FT, ['torso','l_thigh']),
                 ribs=torso & (x < 160) & (195 < y) & (y < 320),
                 flank=torso & (130 < y) & (y < 400))
    for side, sign in [('l_',1), ('r_',-1)]:
        u = x*sign
        masks[side+'elbow'] = (abs(u-348) < 29) & np.isin(FT,[side+'upperarm',side+'forearm'])
        masks[side+'hand'] = (u > 550) & (FT == side+'hand')
        masks[side+'foot'] = (u > 0) & (y < -804)
        masks[side+'calf'] = (u > 0) & (-775 < y) & (y < -525)
    return masks


PATCH = patches()
# Y is affine on each closed triangle. Include every corner, even outside its centroid band.
IDS = {k: np.unique(F[m]) for k,m in PATCH.items()}
IDS['global'] = np.arange(len(REST))
NOSE = np.argmax(np.where((abs(REST[:,0]) < 12) & (REST[:,1] > 630) &
                          (REST[:,1] < 700), REST[:,2], -np.inf))


def lows(v):
    minima = {k:int(ids[v[ids,1].argmin()]) for k,ids in IDS.items()}
    plane = float(v[minima['hip'],1])
    return {k:[*v[i].astype(float).round(3).tolist(), round(float(v[i,1])-plane,3), i]
            for k,i in minima.items()}


def arm_gap(v):
    a = RJ['r_uparm']
    d = RJ['r_lowarm'] - a
    t = (REST[F].mean(1)-a) @ d / (d @ d)
    result = surfaces.contact(v,F,np.flatnonzero((FT=='r_upperarm') & (t>.48)),
                              np.flatnonzero(FT=='torso'),diagnose.crossings(v,F),3.)
    return dict(mm=round(float(result['gap_mm']),4), crossings=result['crossings'])


def unit(d):
    return d/norm(d)


def angle(a,b):
    return round(float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1)))),2)


def pitch(d):
    return round(float(np.degrees(np.arctan2(d[1],norm(d[[0,2]])))),2)


def measure(a):
    v = a['v'].astype(float)
    if v.shape != REST.shape or not np.array_equal(a['f'],F) or not np.isfinite(v).all():
        raise ValueError('Expected finite native LOD1 skin in canonical face order')
    j = dict(zip(a['names'],a['joints'].astype(float)))
    rest = dict(zip(a['names'],a['rest_joints'].astype(float)))
    def mid(k):
        return (j['r_'+k]+j['l_'+k])/2
    def dz(k):
        return round(float(j['r_'+k][2]-j['l_'+k][2]),3)
    def turn(a,b,c):
        return angle(b-a,c-b)

    hip, knee, ankle, shoulder = map(mid, ('upleg','lowleg','foot','uparm'))
    spine = [j['c_spine'+str(i)] for i in range(4)]
    turns = dict(hip=turn(knee,hip,shoulder),knee=turn(hip,knee,ankle),
                 spine1=turn(*spine[:3]),spine2=turn(*spine[1:]),
                 neck=turn(spine[3],j['c_neck'],j['c_head']))
    errors = []
    for side in ('r_','l_'):
        for joint, chain in [('elbow',('uparm','lowarm','wrist')),('knee',('upleg','lowleg','foot'))]:
            names = [side+k for k in chain]
            turns[side+joint] = turn(*(j[n] for n in names))
            for u,w in zip(names,names[1:]):
                errors.append(abs(norm(j[u]-j[w])-norm(rest[u]-rest[w])))
    eye = j['l_eye']-j['r_eye']
    gaze = unit(sum(j[s+'eye_null']-j[s+'eye'] for s in ('r_','l_')))
    return dict(low_xyz_dy_id=lows(v),
                dz_mm=dict(R_L_shoulder=dz('uparm'),R_L_knee=dz('lowleg'),R_L_ankle=dz('foot'),
                           R_knee_foot=round(float(j['r_lowleg'][2]-j['r_foot'][2]),3),
                           shoulder_hip=round(float(shoulder[2]-hip[2]),3)),
                chest_pitch_deg=pitch(spine[3]-spine[2]), trunk_pitch_deg=pitch(shoulder-hip),
                overhead_shoulder_hip_knee_deg=angle((shoulder-hip)[::2],(knee-hip)[::2]),
                turn_deg=turns,max_length_error_mm=round(float(max(errors)),6),
                shoulders_RL=[j[s+'_uparm'].round(2).tolist() for s in 'rl'],
                nose_xyz=v[NOSE].round(2).tolist(),gaze=gaze.round(5).tolist(),
                eye_roll_deg=round(float(np.degrees(np.arctan2(eye[1],eye[0]))),2),
                R_upperarm_torso=arm_gap(v))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+')
    for path in parser.parse_args().paths:
        with np.load(path) as archive:
            print(json.dumps(dict(path=path,**measure(archive)),allow_nan=False,separators=(',',':')))
