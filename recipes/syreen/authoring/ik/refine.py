"""Generate control-space separation proposals from strict triangle crossings."""
import numpy as np
import torch

import diagnose
from mhr._torch_rig import _state_multiply, _transform_points


@torch.no_grad()
def skin_samples(rig, params, identity, ids):
    """Slice only the final corrective rows and LBS influences for witness vertices."""
    model = rig.model
    char = model.character_torch
    net = model.pose_correctives_model
    layers = net.pose_dirs_predictor
    weights = layers[-1].weight.reshape(-1,3,layers[-1].in_features)[ids].flatten(0,1)
    jp = torch.as_tensor(params, dtype=torch.float32) @ rig.transform.float().T
    state = char.skeleton(jp)
    features = net._pose_features_from_joint_params(jp)
    offsets = (layers[:-1](features) @ weights.T).reshape(len(params),-1,3)
    coefficients = torch.zeros(1,char.blend_shape.shape_vectors.shape[0])
    coefficients[0,:len(identity)] = torch.as_tensor(identity)
    points = char.blend_shape(coefficients)[:,ids] + offsets
    skin = char.linear_blend_skinning
    w = skin.skin_weights[ids]
    row, col = torch.where(w > 1.e-5)
    transform = _state_multiply(state,skin.inverse_bind_pose)
    joint = skin.skin_indices[ids][row,col]
    moved = _transform_points(transform[:,joint],points[:,row])
    scaled = moved*w[row,col][None,:,None]
    return (torch.zeros_like(points).index_add(1,row,scaled)-state[:,1:2,:3]).numpy()*10


def witness_rows(rig, x, identity, v, pairs, ft):
    """Estimate the change in normal separation at each crossing under native controls."""
    ids, local = np.unique(rig.faces[pairs],return_inverse=True)
    local = local.reshape(len(pairs),2,3)
    tri = v[ids][local].astype(float)
    a,b,c = tri.transpose(2,0,1,3)
    n = np.cross(b-a,c-a)
    n /= np.maximum(1.e-10,np.linalg.norm(n,axis=2,keepdims=True))
    direction = n[:,1]-n[:,0]
    direction /= np.maximum(.1,np.linalg.norm(direction,axis=1,keepdims=True))
    free = rig.free[rig.free>=6]
    p = x[:204]
    step = np.where(p[free]+.002<=rig.hi[free],.002,-.002)
    probes = np.tile(p,(len(free)+1,1))
    probes[1+np.arange(len(free)),free] += step
    positions = skin_samples(rig,probes,identity,ids)
    np.testing.assert_allclose(positions[0],v[ids],atol=.003,rtol=0)
    centers = positions[:,local].mean(axis=3)
    sep = np.einsum('bnd,nd->bn',centers[:,:,0]-centers[:,:,1],direction)
    jac = np.zeros((len(pairs),len(x)))
    jac[:,free] = ((sep[1:]-sep[0])/step[:,None]).T
    # Short incremental relief, rechecking corrected geometry after each step.
    # Local folds need much smaller displacements than separate body parts.
    regions = ft[pairs]
    arm = np.any(np.char.endswith(regions,'arm'),axis=1)
    legs = np.any(regions=='l_thigh',axis=1) & np.any(regions=='r_thigh',axis=1)
    distance = np.where(arm | legs, 9., 2.2)
    weight = np.where(arm | legs, .35, .85)
    return jac*weight[:,None], (jac@x+distance)*weight


def refine(problem, x, identity, rest, ft):
    rig = problem.rig
    f = rig.faces.astype(np.int64)
    baseline = diagnose.crossings(rest,f)
    old = set(map(tuple,baseline))
    best = None
    for iteration in range(5):
        v,_,_ = rig.native(x[:204],identity,True)
        all_pairs = diagnose.crossings(v,f)
        summary = diagnose.crossing_summary(all_pairs,baseline,ft)
        stage = problem.stages[-1]
        stage['crossings'] = summary['by_region']
        # Intra-head oral contacts are tracked, but not targeted by body IK.
        pairs = np.array([pair for pair in all_pairs if tuple(pair) not in old
                          and not np.all(ft[pair]=='head_neck')],dtype=int)
        major = sum(count for key,count in summary['by_region'].items()
                    if ('arm' in key or 'hand' in key or ('l_' in key and 'r_' in key)))
        score = (major,len(pairs))
        if best is None or score<best[0]:
            best = score,x,stage
        if not len(pairs) or iteration==4:
            break
        problem.clearances.append(witness_rows(rig,x,identity,v,pairs,ft))
        x = problem.fit(x,f'clearance {iteration+1}',budget=12)
    best[2]['selected'] = True
    return best[1]
