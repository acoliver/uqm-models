"""Shared helpers: bind the hair object to the head's deform bone and darken the painted scalp.

Used both by build_hair.py (to make Commander_Hair.blend) and by append_hair.py (to append the
hair collection onto another copy of the same rig).  The hair object's local space is the local space
of ICT.head, so the binding is derived from the target scene's own ICT.head and rig and works unchanged
if that head was moved.
"""
import bpy
from mathutils import Matrix

HEAD = 'ICT.head'
RIG = 'Commander.NativeRig'
BONE = 'DEF-spine.006'        # the deform bone that carries 100% of the skull weight of ICT.head
MASK_ATTR = 'hair_scalp_mask'
SCALP_COLOR = (0.040, 0.020, 0.011, 1.0)


def bind_to_head_bone(hair_obj, scene, frame=1):
    """Parent hair_obj to the head bone so it rides the skull exactly like the weighted head mesh.

    The hair is placed with its local axes identical to ICT.head's local axes at `frame`; the stored
    parent-inverse makes that placement the rest relation for every other frame.
    """
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    head = bpy.data.objects[HEAD]
    rig = bpy.data.objects[RIG]
    pb = rig.pose.bones[BONE]
    head_world = head.matrix_world.copy()
    # Blender parents to a bone's TAIL, hence the translation along the bone's local Y.
    bone_frame = rig.matrix_world @ pb.matrix @ Matrix.Translation((0.0, pb.bone.length, 0.0))
    hair_obj.parent = rig
    hair_obj.parent_type = 'BONE'
    hair_obj.parent_bone = BONE
    hair_obj.matrix_parent_inverse = bone_frame.inverted() @ head_world
    hair_obj.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    return head_world


def ensure_scalp_group():
    """Node group that tints the painted scalp toward dark hair colour using a per-vertex mask."""
    name = 'Commander.ScalpHairBlend'
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]
    g = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    g.interface.new_socket('Color', in_out='INPUT', socket_type='NodeSocketColor')
    g.interface.new_socket('Color', in_out='OUTPUT', socket_type='NodeSocketColor')
    gi = g.nodes.new('NodeGroupInput'); go = g.nodes.new('NodeGroupOutput')
    at = g.nodes.new('ShaderNodeAttribute'); at.attribute_name = MASK_ATTR; at.attribute_type = 'GEOMETRY'
    mr = g.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = 0.0
    mr.inputs['From Max'].default_value = 1.0; mr.inputs['To Max'].default_value = 0.93
    scalp = g.nodes.new('ShaderNodeMix'); scalp.data_type = 'RGBA'; scalp.blend_type = 'MIX'
    scalp.inputs['B'].default_value = SCALP_COLOR
    gi.location = (-500, 0); at.location = (-500, -200); mr.location = (-300, -200)
    scalp.location = (-100, 0); go.location = (150, 0)
    g.links.new(at.outputs['Fac'], mr.inputs['Value'])
    g.links.new(mr.outputs['Result'], scalp.inputs['Factor'])
    g.links.new(gi.outputs[0], scalp.inputs['A'])
    g.links.new(scalp.outputs['Result'], go.inputs[0])
    return g


def darken_scalp(head_obj=None):
    """Insert the scalp tint in front of the skin's Base Color and Emission Color. Idempotent."""
    head_obj = head_obj or bpy.data.objects[HEAD]
    mat = head_obj.data.materials['skin']
    nt = mat.node_tree
    if any(n.type == 'GROUP' and n.node_tree and n.node_tree.name == 'Commander.ScalpHairBlend' for n in nt.nodes):
        return
    grp = ensure_scalp_group()
    bsdf = nt.nodes['Principled BSDF']
    for sock in ('Base Color', 'Emission Color'):
        link = bsdf.inputs[sock].links[0]
        src = link.from_socket
        n = nt.nodes.new('ShaderNodeGroup'); n.node_tree = grp
        n.label = 'Scalp hair tint (' + sock + ')'
        n.location = (bsdf.location.x - 220, bsdf.location.y - 120 * (1 if sock == 'Base Color' else 2))
        nt.links.remove(link)
        nt.links.new(src, n.inputs[0])
        nt.links.new(n.outputs[0], bsdf.inputs[sock])


def set_mask(head_obj, values):
    me = head_obj.data
    a = me.attributes.get(MASK_ATTR) or me.attributes.new(MASK_ATTR, 'FLOAT', 'POINT')
    a.data.foreach_set('value', values)
    me.update()
