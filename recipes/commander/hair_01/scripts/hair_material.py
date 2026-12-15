import bpy

MAT = 'Commander.Hair.Mat'


def make_material(root=(0.010, 0.0050, 0.0025), tip=(0.056, 0.0255, 0.0100), emission=0.07,
                  rough=0.42, spec=0.45):
    if MAT in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[MAT])
    m = bpy.data.materials.new(MAT)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    hi = nt.nodes.new('ShaderNodeHairInfo')
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    mr = nt.nodes.new('ShaderNodeMapRange')
    mul = nt.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
    mul.inputs['Factor'].default_value = 1.0
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0; cr.elements[0].color = (*root, 1)
    cr.elements[1].position = 1.0; cr.elements[1].color = (*tip, 1)
    mr.inputs['From Min'].default_value = 0.0; mr.inputs['From Max'].default_value = 1.0
    mr.inputs['To Min'].default_value = 0.6; mr.inputs['To Max'].default_value = 1.3
    hi.location = (-700, 0); ramp.location = (-450, 150); mr.location = (-450, -150)
    mul.location = (-220, 50); bsdf.location = (0, 0); out.location = (300, 0)
    nt.links.new(hi.outputs['Intercept'], ramp.inputs['Fac'])
    nt.links.new(hi.outputs['Random'], mr.inputs['Value'])
    nt.links.new(ramp.outputs['Color'], mul.inputs['A'])
    nt.links.new(mr.outputs['Result'], mul.inputs['B'])
    nt.links.new(mul.outputs['Result'], bsdf.inputs['Base Color'])
    nt.links.new(mul.outputs['Result'], bsdf.inputs['Emission Color'])
    bsdf.inputs['Roughness'].default_value = rough
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Specular IOR Level'].default_value = spec
    bsdf.inputs['Emission Strength'].default_value = emission
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return m
