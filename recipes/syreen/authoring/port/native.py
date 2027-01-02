"""Evaluate the same MHR as body/build.py, without its staging or root transform."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.build import MHR, ASSETS

@lru_cache(None)
def model():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return MHR.from_files(folder=str(ASSETS),device=torch.device('cpu'),lod=1,
                          wants_pose_correctives=True)

@torch.no_grad()
def evaluate(changes=None,identity0=0.):
    m=model()
    names=list(m.character_torch.parameter_transform.parameter_names)
    params=torch.zeros((1,204),dtype=torch.float32)
    for k,x in (changes or {}).items():
        params[0,names.index(k)]=x
    identity=torch.zeros((1,m.get_num_identity_blendshapes()))
    identity[0,0]=identity0
    expr=torch.zeros((1,m.get_num_face_expression_blendshapes()))
    v,s=m(identity,params,expr,apply_correctives=bool(changes))
    return (v[0].numpy().astype(float)*10,m.faces.numpy().astype(int),s[0].numpy().astype(float),
            list(m.character_torch.skeleton.joint_names))


def head():
    v,f,s,n=evaluate()
    lbs=model().character_torch.linear_blend_skinning
    bones=lbs.skin_indices.numpy()
    weights=lbs.skin_weights.numpy()
    region=(weights*(bones>=n.index('c_neck'))).sum(1)
    ids=np.flatnonzero((v[:,1]>1495)&(region>.28))
    faces=np.searchsorted(ids,f[np.isin(f,ids).all(1)])
    return dict(rest=v[ids],faces=faces,ids=ids,head_state=s[n.index('c_head')],
                skin_indices=bones[ids],skin_weights=weights[ids],count=len(v))

if __name__=='__main__':
    np.savez('measure.npz',**head())
