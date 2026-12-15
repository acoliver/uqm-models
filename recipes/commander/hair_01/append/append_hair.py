"""Append the Commander hair onto another copy of the same rig and bind it to the head.

    blender -b TARGET.blend --python append_hair.py -- [--save OUT.blend] [--lib PATH_TO_Commander_Hair_Collection.blend]

Needs in the target scene (same rig as Commander_Speaking.blend): object ICT.head (with its 'skin' material),
armature Commander.NativeRig with deform bone DEF-spine.006.  The target's ICT.head must have the same
23,087 vertices (hair_scalp_mask is stored per vertex).  hair_attach.py must sit next to this script.
Writes nothing unless --save is given.
"""
import sys
from pathlib import Path
import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hair_attach as ha

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
lib = Path(argv[argv.index('--lib') + 1]) if '--lib' in argv else HERE / 'Commander_Hair_Collection.blend'
save = Path(argv[argv.index('--save') + 1]) if '--save' in argv else None

scene = bpy.context.scene
assert 'Commander.Hair' not in bpy.data.objects, 'hair already present'
for need in (ha.HEAD, ha.RIG):
    assert need in bpy.data.objects, f'missing {need}'
head = bpy.data.objects[ha.HEAD]

with bpy.data.libraries.load(str(lib), link=False) as (src, dst):
    assert 'Commander.Hair' in src.collections
    dst.collections = ['Commander.Hair']
col = dst.collections[0]
scene.collection.children.link(col)
obj = bpy.data.objects['Commander.Hair']

mask = list(obj['scalp_mask'])
assert len(mask) == len(head.data.vertices) == obj['scalp_mask_vertex_count'], 'ICT.head vertex count differs'
ha.set_mask(head, mask)
ha.darken_scalp(head)
ha.bind_to_head_bone(obj, scene, frame=1)
scene.frame_set(scene.frame_start)
print('HAIR APPENDED:', obj.name, 'parent', obj.parent.name, obj.parent_bone)
if save:
    bpy.ops.wm.save_as_mainfile(filepath=str(save), compress=True, relative_remap=True)
    print('SAVED', save)
