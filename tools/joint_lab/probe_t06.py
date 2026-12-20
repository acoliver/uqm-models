import bpy, json
for o in bpy.data.objects:
 if o.type=='MESH':
  print('MESH',o.name,len(o.data.vertices),[(m.name,m.type,m.show_viewport) for m in o.modifiers])
  if 'Commander' in o.name:
   print('KEYS',list(o.data.shape_keys.key_blocks.keys()) if o.data.shape_keys else None)
for o in bpy.data.objects:
 if o.type=='ARMATURE': print('RIG',o.name, [b.name for b in o.data.bones if any(s in b.name.lower() for s in ('elbow','forearm','upper_arm'))][:40])
