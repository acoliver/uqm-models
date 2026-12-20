import bpy, json
body=bpy.data.objects['Commander.NeckV3.Body.NOT_DELIVERABLE']
for m in body.modifiers:
 if m.type=='NODES':
  ng=m.node_group
  print('NODEMOD',m.name,'GN',ng.name,'nodes',[(n.name,n.bl_idname,[(i.name,i.default_value[: ] if hasattr(i.default_value,'__len__') and not isinstance(i.default_value,str) else i.default_value) for i in n.inputs if hasattr(i,'default_value')]) for n in ng.nodes])
  print('LINKS',[(l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name) for l in ng.links])
print('OBJECTS',[(o.name,o.type,o.hide_render,o.hide_get()) for o in bpy.data.objects if o.type in {'CAMERA','LIGHT'}])
print('CAM',bpy.context.scene.camera)
print('MATERIALS',[(m.name,[(n.type,n.inputs.get('Base Color').default_value[:] if n.type=='BSDF_PRINCIPLED' else None) for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED']) for m in bpy.data.materials if m])
