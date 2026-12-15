import bpy, json, sys
s=bpy.context.scene; h=bpy.data.objects['Commander.Hair']
out={}
for f in (1,61,161):
    s.frame_set(f); dg=bpy.context.evaluated_depsgraph_get()
    out[f]=[round(v,6) for row in h.evaluated_get(dg).matrix_world for v in row]
print('MATS', json.dumps(out))
print('PARENT', h.parent.name, h.parent_type, h.parent_bone, 'collections', [c.name for c in h.users_collection])
print('MASKATTR', 'hair_scalp_mask' in bpy.data.objects['ICT.head'].data.attributes, [n.label for n in bpy.data.objects['ICT.head'].data.materials['skin'].node_tree.nodes if n.type=='GROUP'])
