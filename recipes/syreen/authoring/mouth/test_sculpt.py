from pathlib import Path
import sys
import numpy as np
from numpy.linalg import norm
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'checks'))
import diagnose


def test_sculpt():
    import sculpt
    with np.load(root/'studio/shoal/posed.npz') as f:
        a = dict(f)
    with np.load(root/'port/talana.npz') as f:
        h = dict(f)
    out = sculpt.correct(a)
    assert set(out) == {'v','rest'}
    d = out['rest'] - a['rest']
    r, v = [Rotation.from_quat(a[k][3:7]).as_matrix() for k in
            ('studio_rest_head_state','studio_head_state')]
    np.testing.assert_allclose(d @ r, (out['v']-a['v']) @ v, atol=.0001)
    i = list(a['names']).index('c_head')
    x,y,z = (a['rest'] + (a['studio_rest_head_state'][:3]*10-a['rest_joints'][i])).T
    assert not d[(abs(x)>44)|(y>1575)|(y<1530)|(z<115)].any()
    assert norm(d,axis=1).max()<5
    uv = d[h['ids']] @ h['camera'][:3,:2]
    shift = norm(h['controls'] @ uv,axis=1)
    print('control px',shift[33:41].round(2),'max vertex px',norm(uv,axis=1).max())
    assert shift.max()<9 and not shift[:33].any()
    for k in out:
        faces = a['f']
        def normals(t):
            b,c,e = t[faces].transpose(1,0,2).astype(float)
            return np.cross(c-b,e-b)
        n,m = normals(a[k]), normals(out[k])
        cos = (n*m).sum(1)/(norm(n,axis=1)*norm(m,axis=1))
        def pairs(t):
            return set(map(tuple,diagnose.crossings(t,faces)))
        old,new = pairs(a[k]),pairs(out[k])
        print(k, 'min cos',cos.min(),'crossings',len(old),len(new),'new',len(new-old))
        assert cos.min()>0 and not new-old
    seam = [5058,5057,5056,2747,2170,2171,2172]
    def kink(t):
        return abs(np.diff(np.diff(t[seam,1])/np.diff(t[seam,0]))).max()
    print('kink',kink(a['rest']),kink(out['rest']), 'roll gains',d[[2750,2736],2]-d[2747,2])
    assert kink(out['rest']) < .5*kink(a['rest'])
    assert min(d[[2750,2736],2]-d[2747,2])>1.5
    assert d[1007,1]<-.6


if __name__ == '__main__':
    test_sculpt()
