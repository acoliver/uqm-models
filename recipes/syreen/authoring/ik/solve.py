"""Single-frame, CPU-only native MHR IK for orbit.png."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
import torch

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[2]/'human-lab/commander-mhr/runtime'
sys.path.insert(0, str(RUNTIME/'repo'))
from mhr import MHR
sys.path.insert(0, str(HERE.parent/'checks'))
import diagnose

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


class Rig:
    def __init__(self):
        self.model = MHR.from_files(folder=str(RUNTIME/'assets'), device=torch.device('cpu'),
                                    lod=1, wants_pose_correctives=True)
        char = self.model.character_torch
        self.names = np.asarray(char.skeleton.joint_names)
        self.controls = np.asarray(char.parameter_transform.parameter_names[:204])
        self.ids = {n:i for i,n in enumerate(self.names)}
        self.faces = self.model.faces.numpy().astype(np.int32)
        # MHR.forward zero-pads the control vector; identity is a surface basis.
        self.transform = char.parameter_transform.parameter_transform[:, :204].double().contiguous()
        self.skeleton = copy.deepcopy(char.skeleton).double()
        self.lo, self.hi = np.zeros((2,204))
        self.lo[3:6], self.hi[3:6] = -np.pi, np.pi
        with np.load(RUNTIME/'assets/rig.npz') as data:
            idx = data['limit_parameter_index']
            self.lo[idx],self.hi[idx] = data['limit_min'],data['limit_max']
        self.free = np.flatnonzero((self.lo < self.hi) & (np.arange(204)<122))

    @torch.no_grad()
    def fk(self, poses: np.ndarray) -> np.ndarray:
        controls = torch.as_tensor(poses,dtype=torch.float64)
        state = self.skeleton(controls @ self.transform.T).numpy()
        return (state[:,:,:3] - state[:,1:2,:3])*10

    @torch.no_grad()
    def native(self, params, identity, correctives):
        v,j = self.model(torch.as_tensor(identity[None],dtype=torch.float32),
                         torch.as_tensor(params[None],dtype=torch.float32),
                         torch.zeros(1,self.model.get_num_face_expression_blendshapes()),
                         apply_correctives=correctives)
        joints = j[0,:,:3].numpy()*10
        root = joints[1].copy()
        return v[0].numpy()*10-root, joints-root, root


def jacobian(fun, x, lo, hi):
    """One in-bounds forward or backward probe per free parameter, in one FK batch."""
    if np.any(lo >= hi):
        raise ValueError('Remove locked parameters before differencing')
    step = np.minimum(1.e-5, (hi-lo)*.5)
    probe = np.clip(x+np.where(x+step <= hi,step,-step),lo,hi)
    values = fun(np.vstack([x, x+np.diag(probe-x)]))
    return ((values[1:]-values[0])/(probe-x)[:,None]).T

# Anatomical sides. Orbit image u,v; inferred root-relative Z (mm); tolerances
# in pixels and mm. Occluded ankles and spinal landmarks have weaker weights.
GOALS = {
    'root': (1015,493,0,13,10),
    'c_spine0': (1040,516,-30,48,65), 'c_spine1': (1152,534,-40,38,80),
    'c_spine2': (1267,517,-52,32,80), 'c_spine3': (1438,430,-60,31,78),
    'c_neck': (1510,363,0,24,68), 'c_head': (1540,303,56,21,70),
    'r_eye': (1510,218,125,11,70), 'l_eye': (1581,210,125,11,70),
    'r_clavicle': (1465,362,65,42,75), 'l_clavicle': (1530,393,45,42,75),
    'r_uparm': (1340,351,106,14,55), 'l_uparm': (1664,431,-28,19,60),
    'r_lowarm': (1137,535,246,9,39), 'l_lowarm': (1716,629,145,14,55),
    'r_wrist': (1241,645,420,9,50), 'l_wrist': (1509,632,397,9,50),
    'r_upleg': (995,439,62,30,38), 'l_upleg': (1000,551,-60,19,38),
    'r_lowleg': (790,562,409,5,42), 'l_lowleg': (650,526,87,26,60),
    'r_foot': (377,530,312,38,85), 'l_foot': (222,558,-30,57,88),
    'r_ball': (263,564,402,32,86), 'l_ball': (110,596,110,32,86),
}
TIPS = {'r': [(1379,725),(1354,734),(1332,733),(1302,721),(1350,684)],
        'l': [(1375,707),(1399,719),(1421,716),(1444,708),(1396,677)]}
DIGITS = ('index','middle','ring','pinky','thumb')


def prior(rig):
    p, sigma = np.zeros(204),np.full(204,.65)
    def set_values(names, values, spread):
        for n,v,s in zip(names,values,spread,strict=True):
            i = list(rig.controls).index(n)
            p[i],sigma[i] = v,s
    set_values(('root_rx','root_ry','root_rz'),(-.23,1.00,-1.70),(.53,.52,.38))
    for i in ('0','1'):
        set_values(['spine_'+axis+i for axis in ('twist','lean','bend')],
                   (-.37,.48,-.15),(.48,.35,.43))
    for k in ('neck','head'):
        set_values([k+'_'+axis for axis in ('twist','lean','bend')],
                   (-.1,.28,.15),(.46,.29,.36))
    for side in 'rl':
        def limb(keys,values,spread):
            set_values([side+'_'+key for key in keys.split()],values,spread)
        limb('clavicle_ry clavicle_rz uparm_twist uparm_ry uparm_rz elbow_bend lowarm_twist wrist_ry wrist_rz',
             [.18,.19,.7,-.36,.63,1.05,-1.,0.,0.] if side=='r' else
             [.19,.20,.42,.27,.48,.95,-1.,0.,0.], [.21,.23,.85,.76,.75,.65,.95,.36,.45])
        limb('upleg_twist upleg_ry upleg_rz knee_bend lowleg_twist foot_bend foot_lean0 ball_bend',
             [0,.07,-.94,1.06,0,-.45,0,0] if side=='r' else
             [0,-.16,-.35,.60,0,-.36,0,0], [.55,.4,.49,.38,.28,.38,.25,.2])
        for digit in DIGITS[:-1]:
            limb(' '.join(digit+suffix for suffix in ('1_rx','1_ry','1_rz','2_rz','3_rz')),
                 [0.,0.,.10,.16,.07],[.09,.135,.19,.14,.10])
        limb('thumb0_ry thumb0_rz thumb1_rx thumb1_ry thumb1_rz thumb2_rz thumb3_rz',
             [0,0,0,0,.13,.14,.1],[.24,.23,.17,.18,.24,.21,.19])
    return p,sigma


def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)


def project(xyz, camera):
    return xyz[...,:2]*[1,-1]*camera[...,None,:1]+camera[...,None,1:]


class Problem:
    def __init__(self, rig, scale, offset):
        self.rig = rig
        p, sigma = prior(rig)
        self.start = np.r_[p,scale or 1.087,offset if offset is not None else (1015,505)]
        self.sigma = np.r_[sigma,.055,70.,60.]
        self.lo = np.r_[rig.lo,.92,920,420]
        self.hi = np.r_[rig.hi,1.23,1120,580]
        self.camera = ([] if scale else [204]) + ([] if offset is not None else [205,206])
        self.idx = np.array([rig.ids[k] for k in GOALS])
        self.goals = np.array(list(GOALS.values()))
        self.stages = []
        self.clearances = []

    def residual(self, x, hands):
        p, camera = x[:,:204], x[:,204:]
        j = self.rig.fk(p)
        uv = project(j,camera)
        g = self.goals
        rows = [(x-self.start)/self.sigma,
                (uv[:,self.idx]-g[:,:2])/g[:,3:4], (j[:,self.idx,2]-g[:,2])/g[:,4]]
        def pt(name): return j[:,self.rig.ids[name]]
        # Orient the skull independently of the side bend of the trunk.
        gaze = unit(pt('r_eye_null')+pt('l_eye_null')-pt('r_eye')-pt('l_eye'))
        rows += [(unit(pt('l_eye')-pt('r_eye'))-[.995,.098,0])/.048,
                 (gaze-[0,-.055,.998])/.065,
                 (p[:,[26,29]]+.04)/.22, (p[:,[7,9,11]]-p[:,[13,15,17]])/.42]
        # Keep both forearms in front of the trunk. Allow depth differences
        # consistent with a slightly pitched common support plane.
        rows += [(pt('r_wrist')[:,2]-pt('l_wrist')[:,2]-15)/10]
        rows.append((pt("r_ball")-pt("r_foot")-pt("l_ball")+pt("l_foot"))/35)
        rows.append((p[:,[50,59]]+.02)/.35)
        # The far knee can straighten to match the occluded ankle. Keep its
        # relaxed flexion during clearance steps as well as the initial fit.
        rows.append((p[:,62]-.63)/.095)
        def gap(a,b,r):
            rows.append(np.minimum(0,np.linalg.norm(a-b,axis=-1)-r)/3.)
        for s,sign in [('r',1),('l',-1)]:
            def arm(k): return pt(s+'_'+k)
            elbow,wrist = arm('lowarm'),arm('wrist')
            # Soft exclusion volumes sampled on shafts away from the sockets.
            for k in ('c_spine1','c_spine2','c_spine3'):
                for sample in (elbow,.55*elbow+.45*arm('uparm'),.6*elbow+.4*wrist):
                    gap(sample,pt(k),204)
            if not hands:
                continue
            axis = arm('middle1')-wrist
            down = sign*unit(np.cross(arm('index1')-arm('pinky1'),axis))
            rows += [(down-[0,-.925,-.38])/.115,
                     (unit(axis)-[sign*.61,-.34,.715])/.155]
            for digit,goal in zip(DIGITS,TIPS[s]):
                tip = arm(digit+'_null')
                rows.append((uv[:,self.rig.ids[s+'_'+digit+'_null']]-goal)/(18 if digit=='thumb' else 9))
                rows.append((tip[:,2]-wrist[:,2]-(52 if digit=='thumb' else 98))/33)
            for a,b in zip(DIGITS[:3],DIGITS[1:4]):
                for bone in ('2','3','_null'):
                    gap(arm(a+bone),arm(b+bone),19)
        for part in ('upleg','lowleg'):
            end = 'lowleg' if part=='upleg' else 'foot'
            for t in (.2,.5,.8,1.):
                def sample(s): return (1-t)*pt(s+part)+t*pt(s+end)
                gap(sample('r_'),sample('l_'), 201-55*t if part=='upleg' else 112)
        if hands:
            for a in DIGITS:
                for b in ('index','middle','thumb'):
                    gap(pt('r_'+a+'_null'),pt('l_'+b+'_null'),22)
        for jac, margin in self.clearances:
            rows.append(np.minimum(x @ jac.T - margin, 0.))
        return np.concatenate([r.reshape(len(x),-1) for r in rows],axis=1)

    def fit(self, start, name, hands=True, budget=45):
        active = self.rig.free
        if not hands:
            active = active[active<68]
        free = np.array(list(active)+self.camera)
        lo,hi = self.lo[free],self.hi[free]
        def batch(samples):
            x = np.tile(start,(len(samples),1))
            x[:,free] = samples
            return self.residual(x,hands)
        result = least_squares(lambda q:batch(q[None])[0], start[free],
                               jac=lambda q:jacobian(batch,q,lo,hi),bounds=(lo,hi),
                               x_scale='jac',max_nfev=budget,ftol=2.e-6,xtol=1.e-7)
        x = start.copy()
        x[free] = result.x
        self.stages.append(dict(name=name, evaluations=result.nfev, cost=result.cost,
                                status=result.message, free=len(free)))
        return x


def load_identity(path: Path | None) -> np.ndarray:
    if path is None:
        return np.zeros(45,np.float32)
    data = np.load(path,allow_pickle=False)
    if not isinstance(data,np.ndarray) or data.shape!=(45,) or data.dtype.kind not in 'fiu':
        raise ValueError('Expected a real 45-element .npy vector')
    data = data.astype(np.float32)
    if not np.isfinite(data).all():
        raise ValueError('All identity coefficients must be finite')
    return data


def main(argv=None):
    from refine import refine
    from preview import preview
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identity',type=Path,help='45-element identity.npy (default zeros)')
    parser.add_argument('--scale',type=float,help='fix px/mm instead of fitting')
    parser.add_argument('--offset',nargs=2,type=float,metavar=('U','V'),help='fix root pixel')
    parser.add_argument('--out',type=Path,default=Path('output'),help='new directory relative to ik/ (default output)')
    args = parser.parse_args(argv)
    out = (HERE/args.out).resolve()
    if not out.is_relative_to(HERE) or out==HERE:
        raise ValueError('Choose an output directory under ik/')
    if args.scale is not None and not (0 < args.scale < np.finfo(np.float32).max):
        raise ValueError('Expected a positive finite scale')
    if args.offset is not None and not np.isfinite(np.asarray(args.offset,np.float32)).all():
        raise ValueError('Expected finite pixel coordinates')
    if out.exists():
        raise FileExistsError(f'{out} already exists. Supply a new --out folder.')
    identity = load_identity(args.identity)
    rig = Rig()
    problem = Problem(rig,args.scale,args.offset)
    rest,rj,_ = rig.native(np.zeros(204),identity,False)
    vt,ft = diagnose.tags(rig.faces,len(rest))
    t = perf_counter()
    body = problem.fit(problem.start,'body',hands=False)
    full = problem.fit(body,'whole pose')
    fit_time = perf_counter()-t
    solved = refine(problem,full,identity,rest,ft)
    solve_time = perf_counter()-t
    params,camera = solved[:204].astype(np.float32),solved[204:].astype(np.float32)
    v,j,root = rig.native(params,identity,True)
    np.testing.assert_allclose(rig.fk(params[None])[0],j,atol=.002,rtol=0)
    checks = diagnose.diagnose(v,rest,rig.faces,j,rj,rig.names)
    coords = np.column_stack([project(j,camera),j[:,2]])
    report = dict(reference='../../obsidian/ember/release/orbit.png',
                  identity=str(args.identity) if args.identity else 'zero',
                  camera=dict(scale=float(camera[0]),offset=camera[1:].tolist()),
                  free=rig.controls[rig.free].tolist(),stages=problem.stages,
                  body_and_hands_seconds=fit_time,including_refinement_seconds=solve_time,
                  uv_px_depth_mm=dict(zip(rig.names,coords.round(3).tolist())),
                  targets_uv_z_sigmaUV_sigmaZ=GOALS,tip_targets=TIPS,checks=checks)
    text = json.dumps(report,indent=2,allow_nan=False)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'posed.npz',v=v,rest=rest,f=rig.faces,joints=j,names=rig.names,
                        rest_joints=rj,params=params,identity=identity,scale=camera[0],
                        offset=camera[1:],root_translation_mm=root,pose_correctives=True,
                        parameter_names=rig.controls)
    preview(v,rest,rig.faces,vt,camera,out/'preview.png')
    (out/'report.json').write_text(text+'\n')
    print(out, f'IK {fit_time:.2f}s, with refinement {solve_time:.2f}s',
          'right knee (u,v,z)',coords[rig.ids['r_lowleg']].round(2),
          'crossings',checks['crossings']['by_region'])


if __name__=='__main__':
    main()
