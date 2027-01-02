from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image

here = Path(__file__).resolve().parent
root = here.parent
sys.path[:0] = [str(root), str(root/'checks')]
import diagnose
from studio import still
from mouth.sculpt import _SEAM


def crop(p, f):
    n = still.normals(p, f)
    screen = (p-[3,1554,0])*[14,-14,1]+[560,238,0]
    _, ids, bary = still.raster(screen,f,1120,476)
    normal = still.unit((n[f[ids]]*bary[...,None]).sum(2))
    return np.clip(44+185*(normal @ [-.3,.65,.7]),0,255).astype('uint8')


def test_expression():
    from arc.expression import correct
    with np.load(root/'sound/posed.npz') as data:
        a = still.combine(dict(data))
    for value in a.values():
        if isinstance(value,np.ndarray):
            value.flags.writeable = False
    bind = a['studio_rest_head_state']
    origin = bind[:3]*10-a['rest_joints'][list(a['names']).index('c_head')]
    x,y,z = (a['rest']+origin).T
    outside = (abs(x)>44)|(y>1575)|(y<1530)|(z<115)
    r,s = [Rotation.from_quat(state[3:7]).as_matrix() for state in (bind,a['studio_head_state'])]
    lo,hi = correct(a,0),correct(a)
    f = a['f']
    def pairs(p):
        return set(map(tuple,diagnose.crossings(p,f)))
    def normals(p):
        b,c,d = p[f].astype(float).transpose(1,0,2)
        return still.unit(np.cross(c-b,d-b))
    baseline = {k:pairs(a[k]) for k in lo}
    for k in lo:
        assert np.array_equal(correct(a,-1)[k],lo[k])
        assert np.array_equal(correct(a,2)[k],hi[k])
        assert np.array_equal(lo[k][2747],hi[k][2747])
    images = []
    for t in np.linspace(0,1,5):
        out = correct(a,t)
        assert set(out)=={'v','rest'}
        d = out['rest']-a['rest']
        np.testing.assert_allclose(d@r,(out['v']-a['v'])@s,atol=.0001)
        assert min(d[[2750,2736],2]-d[2747,2])>1.5
        p = out['rest']+origin
        u,h = p[_SEAM,:2].T
        kink = abs(np.diff(np.diff(h)/np.diff(u))).max()
        print(t,h[[0,10,-1]],'kink',kink)
        assert abs(h[-1]-h[0]-2*t)<.05 and kink<.08
        if t==0:
            assert abs(h-h[::-1]).max()<.15
        if t in (0,1):
            images.append(crop(p,f))
        for k,b in out.items():
            assert b.dtype==a[k].dtype and np.array_equal(b[outside],a[k][outside])
            np.testing.assert_allclose(b,lo[k]+t*(hi[k]-lo[k]),atol=.0002,rtol=0)
            cos = (normals(b)*normals(a[k])).sum(1).min()
            new = pairs(b)-baseline[k]
            print(k,cos,'new',len(new),list(new)[:3])
            assert cos>0 and not new
    Image.fromarray(np.vstack(images)).resize((640,544)).save(here/'matte.png')


if __name__=='__main__':
    test_expression()
