"""From Commander_Hair.blend write the append-ready library (hair collection only, no rig/head/body).
blender -b H/Commander_Hair.blend --python make_library.py -- OUT_LIB.blend
"""
import sys
from pathlib import Path
import bpy
out = Path(sys.argv[sys.argv.index('--') + 1:][0])
col = bpy.data.collections['Commander.Hair']
obj = bpy.data.objects['Commander.Hair']
# Keep the library free of rig dependencies: the binding is rebuilt by append_hair.py on the target rig.
obj.parent = None
obj.matrix_parent_inverse.identity()
obj['append_note'] = 'Local axes = ICT.head local axes at frame 1. Run append_hair.py to bind to DEF-spine.006 of Commander.NativeRig.'
bpy.data.libraries.write(str(out), {col}, fake_user=False, compress=True)
print('LIB WRITTEN', out)
