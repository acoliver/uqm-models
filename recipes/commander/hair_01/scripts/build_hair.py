"""Build Commander_Hair.blend from the read-only speech scene.

blender -b SOURCE.blend --python build_hair.py -- OUT.blend [regen]
"""
import sys
from pathlib import Path
import numpy as np
import bpy

HERE = Path(__file__).resolve().parent
H = HERE.parent
sys.path[:0] = [str(HERE)]
import hair_gen as hg
import hair_attach as ha

args = sys.argv[sys.argv.index('--') + 1:]
out_blend = Path(args[0])
regen = 'regen' in args
cache = H / 'work' / 'strands.npz'
cache.parent.mkdir(exist_ok=True)

s = bpy.context.scene
s.frame_set(1)
head = bpy.data.objects[ha.HEAD]
dg = bpy.context.evaluated_depsgraph_get()
ev = head.evaluated_get(dg)
m = ev.to_mesh()
co = np.empty(len(m.vertices) * 3); m.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
tr = np.empty(len(m.loop_triangles) * 3, np.int32); m.loop_triangles.foreach_get('vertices', tr); tr = tr.reshape(-1, 3)
ev.to_mesh_clear()
assert len(co) == len(head.data.vertices)

if regen or not cache.exists():
    pts, rad, roots, guides = hg.build(co, tr)
    np.savez(cache, pts=pts, rad=rad, roots=roots, guides=guides)
d = np.load(cache)
pts, rad = d['pts'], d['rad']
M, N, _ = pts.shape
print('strands', M, 'points/strand', N, flush=True)

# scalp mask (per vertex) used by the skin tint
mask = hg.smooth(hg.signed_d(co), -0.006, 0.012).astype(np.float32)
ha.set_mask(head, mask)
ha.darken_scalp(head)

# --- hair object -----------------------------------------------------------------------------
for name in ('Commander.Hair',):
    if name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[name])
cu = bpy.data.hair_curves.new('Commander.Hair')
cu.add_curves([N] * M)
cu.points.foreach_set('position', pts.reshape(-1))
cu.points.foreach_set('radius', rad.reshape(-1))
cu.update_tag()
obj = bpy.data.objects.new('Commander.Hair', cu)
col = bpy.data.collections.get('Commander.Hair') or bpy.data.collections.new('Commander.Hair')
if col.name not in [c.name for c in s.collection.children]:
    s.collection.children.link(col)
col.objects.link(obj)

# --- material ----------------------------------------------------------------------------------
sys.path.insert(0, str(HERE))
import hair_material as hm
mat = hm.make_material()
cu.materials.append(mat)

# --- bind to head bone ---------------------------------------------------------------------------
ha.bind_to_head_bone(obj, s, frame=1)
obj['hair_head_local'] = 'object-local axes identical to ICT.head at frame 1'
obj['hair_bone'] = ha.BONE
obj['scalp_mask'] = [float(v) for v in mask]
obj['scalp_mask_vertex_count'] = int(len(mask))
s.frame_set(1)

bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True, relative_remap=True)
print('SAVED', out_blend, flush=True)
