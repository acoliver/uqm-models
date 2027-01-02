"""Build a native MHR reclining body using joint controls and pose correctives."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.optimize import least_squares
from PIL import Image
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = HERE.parents[3]
S = R / 'scratch/human-lab/pose-system/repair/model-study'
MHR_HOME = R / 'scratch/human-lab/commander-mhr'
ASSETS = MHR_HOME / 'runtime/assets'
sys.path.insert(0, str(MHR_HOME / 'runtime/repo'))
from mhr import MHR


def build():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = MHR.from_files(folder=str(ASSETS), device=torch.device('cpu'), lod=1,
                           wants_pose_correctives=True)
    names = list(model.character_torch.parameter_transform.parameter_names)
    pose = torch.zeros((1, 204), dtype=torch.float32)
    values = {
        'root_rz': -np.pi / 2,
        'spine0_rx_flexible': -0.10, 'spine1_rx_flexible': -0.10,
        'spine2_rx_flexible': -0.08, 'spine3_rx_flexible': -0.06,
        'neck_lean': 0.02, 'head_lean': 0.0,
        'l_uparm_ry': -0.38, 'r_uparm_ry': 0.38,
        'l_uparm_rz': -0.55, 'r_uparm_rz': 0.55,
        'l_elbow_bend': 1.35, 'r_elbow_bend': 1.35,
        'l_wrist_ry': -0.10, 'r_wrist_ry': -0.10,
        'l_upleg_ry': 0.48, 'r_upleg_ry': 0.40,
        'l_upleg_rz': -0.18, 'r_upleg_rz': 0.18,
        'l_knee_bend': 1.30, 'r_knee_bend': 1.12,
        'l_foot_bend': -0.15, 'r_foot_bend': -0.12,
        'scale_uparms': 0.025, 'scale_lowarms': 0.035,
        'scale_uplegs': 0.035, 'scale_lowlegs': 0.04,
        'scale_spine_length': 0.015,
    }
    for name, val in values.items():
        if name not in names[:204]:
            raise KeyError(f'MHR control missing: {name}')
        pose[0, names.index(name)] = float(val)
    # Keep the new identity distinct from the Commander fit: neutral MHR identity,
    # with a slim, long-limbed proportion profile supplied through native scale controls.
    identity = torch.zeros((1, model.get_num_identity_blendshapes()), dtype=torch.float32)
    face = torch.zeros((1, model.get_num_face_expression_blendshapes()), dtype=torch.float32)
    # Solve both forearms toward the foreground console by native wrist/elbow joints.
    # All solver coordinates are native MHR parameters; no surface point is moved directly.
    rig = np.load(ASSETS / 'rig.npz', allow_pickle=False)
    limits = {}
    for idx, low, high in zip(rig['limit_parameter_index'], rig['limit_min'], rig['limit_max'], strict=True):
        limits[int(idx)] = (float(low), float(high))
    for idx, (low, high) in limits.items():
        pose[0, idx] = torch.clamp(pose[0, idx], low, high)
    free_names = [f'r_{control}' for control in (
        'clavicle_rx', 'clavicle_ry', 'clavicle_rz', 'uparm_twist', 'uparm_ry',
        'uparm_rz', 'elbow_bend', 'lowarm_twist', 'wrist_ry', 'wrist_rz')]
    proposed = np.asarray([names.index(n) for n in free_names], dtype=np.int64)
    seed = pose[0].numpy().copy()
    active = [i for i in proposed if limits.get(int(i), (-1.7, 1.7))[0] < limits.get(int(i), (-1.7, 1.7))[1]]
    free = np.asarray(active, dtype=np.int64)
    free_names = [names[i] for i in free]
    lower = np.asarray([limits.get(int(i), (-1.7, 1.7))[0] for i in free])
    upper = np.asarray([limits.get(int(i), (-1.7, 1.7))[1] for i in free])
    seed[free] = np.clip(seed[free], lower + 1e-5, upper - 1e-5)
    joint_names = list(model.character_torch.skeleton.joint_names)
    wrist_ids = [joint_names.index('r_wrist')]
    elbow_ids = [joint_names.index('r_lowarm')]
    wrist_goal = np.asarray([[420., -220., 220.]], dtype=np.float32) / 10.
    elbow_goal = np.asarray([[455., -120., 100.]], dtype=np.float32) / 10.
    def arm_residual(candidate):
        current = seed.copy()
        current[free] = candidate
        with torch.no_grad():
            _, skel = model(identity, torch.from_numpy(current[None].astype(np.float32)),
                            torch.zeros((1, model.get_num_face_expression_blendshapes())),
                            apply_correctives=True)
        points = skel[0, :, :3].cpu().numpy()
        wrist_error = (points[wrist_ids] - wrist_goal).reshape(-1) * 10.0
        elbow_error = (points[elbow_ids] - elbow_goal).reshape(-1) * 10.0 * .30
        regularizer = (candidate - seed[free]) * 14.0
        return np.concatenate((wrist_error, elbow_error, regularizer))
    solved = least_squares(arm_residual, seed[free], bounds=(lower, upper),
                           max_nfev=70, diff_step=2e-3, ftol=2e-4, xtol=2e-4, gtol=2e-4)
    pose[0, free] = torch.from_numpy(solved.x.astype(np.float32))
    solve_summary = {'success': bool(solved.success), 'cost': float(solved.cost),
                     'evaluations': int(solved.nfev), 'free_controls': free_names,
                     'residual_mm': arm_residual(solved.x).tolist()}
    with torch.no_grad():
        posed, skeleton = model(identity, pose, face, apply_correctives=True)
        rest_pose = torch.zeros_like(pose)
        rest_pose[0, names.index('root_rz')] = -np.pi / 2
        for name, value in values.items():
            if name.startswith('scale_') or name.endswith('_length_flexible'):
                rest_pose[0, names.index(name)] = float(value)
        rest, rest_skeleton = model(identity, rest_pose, face, apply_correctives=False)
    v = posed[0].cpu().numpy().astype(np.float32) * 10.0
    rest_v = rest[0].cpu().numpy().astype(np.float32) * 10.0
    j = skeleton[0, :, :3].cpu().numpy().astype(np.float32) * 10.0
    rj = rest_skeleton[0, :, :3].cpu().numpy().astype(np.float32) * 10.0
    faces = model.faces.cpu().numpy().astype(np.int32)
    # Put torso origin at a stable, documented root location; projection is orthographic.
    root = j[1].copy()
    v -= root; rest_v -= root; j -= root; rj -= root
    scale = np.float32(0.90)
    offset = np.array([1130., 430.], dtype=np.float32)
    np.savez_compressed(HERE / 'posed.npz', v=v, rest=rest_v, f=faces,
                        joints=j, names=np.asarray(model.character_torch.skeleton.joint_names, dtype='U'),
                        rest_joints=rj, params=pose[0].numpy(), identity=identity[0].numpy(),
                        scale=scale, offset=offset, root_translation_mm=root,
                        pose_correctives=np.asarray(True), parameter_names=np.asarray(names[:204], dtype='U'))
    render_preview(v, faces, scale, offset)
    return dict(vertices=len(v), faces=len(faces), joints=len(j), controls=values, arm_joint_solve=solve_summary,
                camera={'scale_px_per_mm': float(scale), 'offset_px': offset.tolist(),
                        'uv_formula': 'uv=[x,-y]*scale+offset'},
                identity='MHR neutral basis; new slim long-limb profile via native scale controls',
                corrective='native MHR pose correctives enabled', reference='../obsidian/ember/release/orbit.png')


def render_preview(v, faces, scale, offset):
    from PIL import ImageDraw
    width, height = 1895, 830
    image = Image.new('RGB', (width, height), '#171a20')
    draw = ImageDraw.Draw(image)
    xyz = v[faces]
    screen = np.column_stack((v[:, 0], -v[:, 1])) * float(scale) + offset
    # Back-to-front painter order; triangle shading stays within one matte suit palette.
    depth = xyz[:, :, 2].mean(axis=1)
    order = np.argsort(depth)
    light = np.array([.25, .65, .72], dtype=np.float64)
    for idx in order:
        tri = xyz[idx]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        normal /= max(float(np.linalg.norm(normal)), 1e-8)
        shade = .70 + .30 * abs(float(normal @ light))
        base = np.array([67, 100, 111], dtype=np.float64) * shade
        color = tuple(np.clip(base, 0, 255).astype(np.uint8).tolist())
        points = [tuple(np.round(screen[i]).astype(int)) for i in faces[idx]]
        draw.polygon(points, fill=color)
    image.save(HERE / 'preview.png')

if __name__ == '__main__':
    report = build()
    (HERE / 'build.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
