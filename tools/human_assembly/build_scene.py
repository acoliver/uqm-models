"""Blender-side implementation. Called only by human_assembly.cli."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Matrix, Quaternion, Vector

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from human_assembly.registration import fit_similarity
from human_assembly.neck import align_cyclic_contours, blend_vertex_weights, contour_arc_parameters
from human_assembly.neck import clip_shape_keys_at_plane, edge_length_bounds, require_edge_length_bound
from human_assembly.neck import filter_visible_faces, require_anchor_residuals, require_reasonable_scale
from human_assembly.neck import correspondence_gaps, is_head_remnant_face, sample_cyclic_contour
from human_assembly.neck import smooth_transition, zipper_triangles
from human_assembly.config import read_config
from human_assembly.pose import shortest_quaternion


def anchor_positions(names):
    result = {}
    for key, name in names.items():
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"required alignment anchor not found: {name}")
        result[key] = tuple(obj.matrix_world.translation)
    return result


def create_clay(name, color=(0.30, 0.31, 0.33, 1.0)):
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = 0.9
    shader.inputs["Metallic"].default_value = 0.0
    return material


def trim_body_head(body, cut_z):
    """Bisect the neck surface without deleting crossing faces or exposing mask helpers."""
    masks = [modifier for modifier in body.modifiers if modifier.type == "MASK"]
    if not masks or any(modifier.vertex_group != "body" or not modifier.show_viewport
                        or not modifier.show_render for modifier in masks):
        raise RuntimeError("body trim requires the active MPFB body-skin mask")
    group_names = {group.index: group.name for group in body.vertex_groups}
    sampler = body.copy()
    sampler.name = "Human.trim_evaluation_sampler"
    sampler.data = body.data
    bpy.context.scene.collection.objects.link(sampler)
    sampler.hide_render = True
    for modifier in list(sampler.modifiers):
        if modifier.type == "MASK":
            sampler.modifiers.remove(modifier)
    bpy.context.view_layer.update()
    evaluated = sampler.evaluated_get(bpy.context.evaluated_depsgraph_get())
    evaluated_mesh = evaluated.to_mesh()
    if len(evaluated_mesh.vertices) != len(body.data.vertices):
        evaluated.to_mesh_clear()
        bpy.data.objects.remove(sampler, do_unlink=True)
        raise RuntimeError("body armature evaluation changed vertex correspondence before neck trim")
    evaluated_world = [evaluated.matrix_world @ vertex.co for vertex in evaluated_mesh.vertices]
    evaluated.to_mesh_clear()
    bpy.data.objects.remove(sampler, do_unlink=True)
    deltas = []
    for vertex, evaluated_point in zip(body.data.vertices, evaluated_world):
        weights = {group_names[item.group]: item.weight for item in vertex.groups
                   if item.group in group_names}
        rest_point = body.matrix_world @ vertex.co
        radial = math.hypot(rest_point.x, rest_point.y)
        semantic = max(weights.get("head", 0.0), weights.get("neck_01", 0.0),
                       weights.get("joint-head", 0.0), weights.get("joint-head-2", 0.0))
        if semantic >= 0.15 and radial < 0.18 and abs(rest_point.z - cut_z) < 0.22:
            deltas.append(evaluated_point.z - rest_point.z)
    if not deltas:
        raise RuntimeError("could not estimate evaluated neck displacement from semantic body vertices")
    rest_cut_z = cut_z - sorted(deltas)[len(deltas) // 2]
    body["human_head_trim_rest_z"] = rest_cut_z
    inverse = body.matrix_world.inverted()
    plane_co = inverse @ Vector((0.0, 0.0, rest_cut_z))
    plane_no = (body.matrix_world.to_3x3().transposed() @ Vector((0.0, 0.0, 1.0))).normalized()
    bm = bmesh.new()
    try:
        bm.from_mesh(body.data)
        bm.verts.ensure_lookup_table()
        deform_layer = bm.verts.layers.deform.active
        if deform_layer is None:
            raise RuntimeError("body mesh has no deform weights for semantic head trim")
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                               plane_co=plane_co, plane_no=plane_no,
                               clear_inner=False, clear_outer=False)
        head_faces = []
        for face in bm.faces:
            points = [body.matrix_world @ vertex.co for vertex in face.verts]
            weights = {}
            for vertex in face.verts:
                for group_index, weight in vertex[deform_layer].items():
                    name = group_names.get(group_index)
                    if name:
                        weights[name] = max(weights.get(name, 0.0), weight)
            if is_head_remnant_face(weights, points, (0.0, 0.0, rest_cut_z), rest_cut_z, 0.18):
                head_faces.append(face)
        if head_faces:
            bmesh.ops.delete(bm, geom=head_faces, context="FACES")
        loose = [vertex for vertex in bm.verts if not vertex.link_faces
                 and plane_no.dot(vertex.co - plane_co) > 1e-7
                 and math.hypot((body.matrix_world @ vertex.co).x,
                                (body.matrix_world @ vertex.co).y) < 0.18]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.to_mesh(body.data)
    finally:
        bm.free()
    body.data.update()



def find_boundary_loops(mesh):
    edge_faces = {}
    for polygon in mesh.polygons:
        vertices = list(polygon.vertices)
        for index, vertex in enumerate(vertices):
            edge = tuple(sorted((vertex, vertices[(index + 1) % len(vertices)])))
            edge_faces[edge] = edge_faces.get(edge, 0) + 1
    adjacency = {}
    for first, second in sorted(edge for edge, count in edge_faces.items() if count == 1):
        adjacency.setdefault(first, []).append(second)
        adjacency.setdefault(second, []).append(first)
    remaining = {tuple(sorted((first, second))) for first, neighbors in adjacency.items() for second in neighbors}
    loops = []
    while remaining:
        first, second = min(remaining)
        loop = [first]
        previous, current = first, second
        remaining.remove((first, second))
        while current != loop[0]:
            loop.append(current)
            options = [neighbor for neighbor in sorted(adjacency[current])
                       if tuple(sorted((current, neighbor))) in remaining and neighbor != previous]
            if not options:
                break
            following = options[0]
            remaining.remove(tuple(sorted((current, following))))
            previous, current = current, following
        if current == loop[0] and len(loop) >= 3:
            loops.append(loop)
        elif loop:
            raise RuntimeError(f"mesh has an open or branching boundary at source vertex {current}")
    return loops



def create_boundary_sampler(source, name):
    sampler = source.copy()
    sampler.name = name
    bpy.context.scene.collection.objects.link(sampler)
    for modifier in list(sampler.modifiers):
        if modifier.type != "ARMATURE":
            sampler.modifiers.remove(modifier)
    sampler.hide_render = True
    sampler.display_type = "WIRE"
    return sampler


def add_boundary_tracking_modifier(bridge, body_source, face_source):
    group = bpy.data.node_groups.new("Human exact neck boundary tracking", "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = group.nodes, group.links
    input_node = nodes.new("NodeGroupInput")
    output_node = nodes.new("NodeGroupOutput")
    side_attribute = nodes.new("GeometryNodeInputNamedAttribute")
    side_attribute.data_type = "INT"
    side_attribute.inputs["Name"].default_value = "seam_side"
    source_index = nodes.new("GeometryNodeInputNamedAttribute")
    source_index.data_type = "INT"
    source_index.inputs["Name"].default_value = "seam_source_index"

    def source_geometry(source):
        info = nodes.new("GeometryNodeObjectInfo")
        info.transform_space = "RELATIVE"
        info.inputs["Object"].default_value = source
        info.inputs["As Instance"].default_value = False
        return info.outputs["Geometry"]

    def side_selection(side):
        compare = nodes.new("FunctionNodeCompare")
        compare.data_type = "INT"
        compare.operation = "EQUAL"
        compare.inputs["B"].default_value = side
        links.new(side_attribute.outputs["Attribute"], compare.inputs["A"])
        return compare.outputs["Result"]

    def snap(input_geometry, source, side):
        sample = nodes.new("GeometryNodeSampleIndex")
        sample.data_type = "FLOAT_VECTOR"
        sample.domain = "POINT"
        links.new(source_geometry(source), sample.inputs["Geometry"])
        position = nodes.new("GeometryNodeInputPosition")
        links.new(position.outputs["Position"], sample.inputs["Value"])
        links.new(source_index.outputs["Attribute"], sample.inputs["Index"])
        set_position = nodes.new("GeometryNodeSetPosition")
        links.new(input_geometry, set_position.inputs["Geometry"])
        links.new(side_selection(side), set_position.inputs["Selection"])
        links.new(sample.outputs["Value"], set_position.inputs["Position"])
        return set_position.outputs["Geometry"]

    body_geometry = snap(input_node.outputs["Geometry"], body_source, 0)
    face_geometry = snap(body_geometry, face_source, 1)
    links.new(face_geometry, output_node.inputs["Geometry"])
    modifier = bridge.modifiers.new("Track evaluated body and face boundaries", "NODES")
    modifier.node_group = group

def create_neck_bridge(body, face_mesh, rig, neck_center):
    """Join the two open contours while retaining source vertex indices verbatim."""
    body_loops = find_boundary_loops(body.data)
    face_loops = find_boundary_loops(face_mesh.data)

    def select_loop(loops, obj, label):
        candidates = []
        for indices in loops:
            points = [obj.matrix_world @ obj.data.vertices[index].co for index in indices]
            mean_z = sum(point.z for point in points) / len(points)
            if abs(mean_z - neck_center[2]) < 0.22:
                center = sum(points, Vector()) / len(points)
                candidates.append(((center - Vector(neck_center)).length, indices, points))
        if not candidates:
            summary = sorted((len(indices), round(sum((obj.matrix_world @ obj.data.vertices[i].co).z
                                                       for i in indices) / len(indices), 4))
                             for indices in loops)
            raise RuntimeError(f"could not locate {label} neck boundary near {neck_center[2]:.4f}: {summary}")
        _, indices, points = min(candidates, key=lambda item: item[0])
        center = Vector((neck_center[0], neck_center[1], 0.0))
        order = sorted(range(len(indices)), key=lambda i: math.atan2(points[i].y - center.y,
                                                                      points[i].x - center.x))
        return [indices[i] for i in order], [points[i] for i in order]

    body_indices, body_world = select_loop(body_loops, body, "body")
    face_indices, face_world = select_loop(face_loops, face_mesh, "face")
    aligned_face = align_cyclic_contours(body_world, face_world)
    remaining = {}
    for index, point in zip(face_indices, face_world):
        remaining.setdefault(tuple(round(float(value), 9) for value in point), []).append(index)
    aligned_indices = []
    for point in aligned_face:
        key = tuple(round(float(value), 9) for value in point)
        if key not in remaining:
            raise RuntimeError("cyclic face contour alignment lost source-index correspondence")
        aligned_indices.append(remaining[key].pop(0))
    face_indices = aligned_indices
    face_world = aligned_face

    if any(abs(body.matrix_world[row][column] - face_mesh.matrix_world[row][column]) > 1e-7
           for row in range(4) for column in range(4)):
        raise RuntimeError("body and face must share an object transform for neck bind-space continuity")
    bridge_matrix = body.matrix_world.copy()
    world_to_bridge = bridge_matrix.inverted()
    body_points = [world_to_bridge @ point for point in body_world]
    face_points = [world_to_bridge @ Vector(point) for point in face_world]
    body_bridge_indices = list(range(len(body_points)))
    body_parameters = contour_arc_parameters(body_world)
    face_parameters = contour_arc_parameters(face_world)
    ring_size = max(len(body_points), len(face_points))
    ring_parameters = [index / ring_size for index in range(ring_size)]
    intermediate_rings = []
    vertices = [tuple(point) for point in body_points]
    for layer in range(1, 5):
        fraction = layer / 5.0
        eased_fraction = smooth_transition(fraction)
        ring_world = []
        for parameter in ring_parameters:
            body_sample = sample_cyclic_contour(body_world, body_parameters, parameter)
            face_sample = sample_cyclic_contour(face_world, face_parameters, parameter)
            ring_world.append(tuple(a + (b - a) * eased_fraction
                                    for a, b in zip(body_sample, face_sample)))
        ring_local = [world_to_bridge @ Vector(point) for point in ring_world]
        indices = list(range(len(vertices), len(vertices) + len(ring_local)))
        vertices.extend(tuple(point) for point in ring_local)
        intermediate_rings.append((indices, contour_arc_parameters(ring_world), ring_world, fraction))
    face_bridge_indices = list(range(len(vertices), len(vertices) + len(face_points)))
    vertices.extend(tuple(point) for point in face_points)
    contours = [(body_bridge_indices, body_parameters)] + [
        (indices, parameters) for indices, parameters, _, _ in intermediate_rings
    ] + [(face_bridge_indices, face_parameters)]
    faces = []
    for (first_indices, first_parameters), (second_indices, second_parameters) in zip(contours, contours[1:]):
        faces.extend(zipper_triangles(first_indices, second_indices, first_parameters, second_parameters))
    mesh = bpy.data.meshes.new("Human neck transition surface")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    bridge_edges = mesh_edges(vertices, faces)
    bridge_min_edge, bridge_max_edge = require_edge_length_bound(vertices, bridge_edges, 0.09)
    bridge = bpy.data.objects.new("Human.neck_transition", mesh)
    bpy.context.scene.collection.objects.link(bridge)
    bridge.matrix_world = bridge_matrix
    bridge.data.materials.append(body.data.materials[0])
    for polygon in mesh.polygons:
        polygon.use_smooth = True

    intermediate_count = sum(len(indices) for indices, _, _, _ in intermediate_rings)
    side_values = ([0] * len(body_bridge_indices) + [-1] * intermediate_count +
                   [1] * len(face_bridge_indices))
    source_values = list(body_indices) + [0] * intermediate_count + list(face_indices)
    side_attribute = mesh.attributes.new(name="seam_side", type="INT", domain="POINT")
    source_attribute = mesh.attributes.new(name="seam_source_index", type="INT", domain="POINT")
    side_attribute.data.foreach_set("value", side_values)
    source_attribute.data.foreach_set("value", source_values)

    group_objects = {group.name: bridge.vertex_groups.new(name=group.name)
                     for group in rig.data.bones if group.use_deform}

    def contour_weights(obj, indices):
        group_names = {group.index: group.name for group in obj.vertex_groups}
        maps = []
        for source_index in indices:
            vertex = obj.data.vertices[source_index]
            weights = {group_names[item.group]: item.weight for item in vertex.groups
                       if group_names.get(item.group) in group_objects and item.weight > 0.0}
            total = sum(weights.values())
            if not weights or abs(total - 1.0) > 1e-3:
                raise RuntimeError(f"neck boundary source vertex {source_index} has invalid deform weight sum {total:.6f}")
            maps.append(weights)
        return maps

    body_weight_maps = contour_weights(body, body_indices)
    face_weight_maps = contour_weights(face_mesh, face_indices)

    def sample_weights(weight_maps, parameters, position):
        index = max(i for i, value in enumerate(parameters) if value <= position)
        following = (index + 1) % len(parameters)
        start = parameters[index]
        end = parameters[following] if following else 1.0
        adjusted = position if position >= start else position + 1.0
        fraction = (adjusted - start) / max(end - start, 1e-12)
        first, second = weight_maps[index], weight_maps[following]
        names = first.keys() | second.keys()
        return {name: first.get(name, 0.0) * (1.0 - fraction) +
                second.get(name, 0.0) * fraction for name in names}

    def assign_weights(index, weights):
        if not weights or abs(sum(weights.values()) - 1.0) > 1e-3:
            raise RuntimeError(f"neck transition vertex {index} has invalid interpolated weights")
        for name, weight in weights.items():
            if name in group_objects and weight > 0.0:
                group_objects[name].add([index], weight, "REPLACE")

    for bridge_index, weights in zip(body_bridge_indices, body_weight_maps):
        assign_weights(bridge_index, weights)
    for bridge_index, weights in zip(face_bridge_indices, face_weight_maps):
        assign_weights(bridge_index, weights)
    for ring_indices, _, _, longitudinal_fraction in intermediate_rings:
        blend = smooth_transition(longitudinal_fraction)
        for bridge_index, parameter in zip(ring_indices, ring_parameters):
            body_weights = sample_weights(body_weight_maps, body_parameters, parameter)
            face_weights = sample_weights(face_weight_maps, face_parameters, parameter)
            assign_weights(bridge_index, blend_vertex_weights(body_weights, face_weights, blend))

    modifier = bridge.modifiers.new("Head and neck articulation", "ARMATURE")
    modifier.object = rig
    body_armature = next((item for item in body.modifiers if item.type == "ARMATURE"), None)
    face_armature = next((item for item in face_mesh.modifiers if item.type == "ARMATURE"), None)
    if body_armature is None or face_armature is None:
        raise RuntimeError("both body and face need armature modifiers for seam deformation")
    modifier.use_deform_preserve_volume = body_armature.use_deform_preserve_volume
    for setting in ("use_vertex_groups", "use_bone_envelopes", "vertex_group",
                    "invert_vertex_group", "use_multi_modifier"):
        if hasattr(modifier, setting) and hasattr(body_armature, setting):
            setattr(modifier, setting, getattr(body_armature, setting))

    body_sampler = create_boundary_sampler(body, "Human.neck_body_sampler")
    face_sampler = create_boundary_sampler(face_mesh, "Human.neck_face_sampler")
    add_boundary_tracking_modifier(bridge, body_sampler, face_sampler)
    if any(poly.area <= 1e-12 for poly in mesh.polygons):
        raise RuntimeError("neck transition bridge contains degenerate faces")
    bridge["body_boundary_vertices"] = len(body_indices)
    bridge["face_boundary_vertices"] = len(face_indices)
    bridge["body_boundary_world"] = json.dumps([list(point) for point in body_world])
    bridge["face_boundary_world"] = json.dumps([list(point) for point in face_world])
    bridge["body_boundary_indices"] = json.dumps(body_indices)
    bridge["face_boundary_indices"] = json.dumps(face_indices)
    bridge["bridge_body_boundary_indices"] = json.dumps(body_bridge_indices)
    bridge["bridge_face_boundary_indices"] = json.dumps(face_bridge_indices)
    bridge["body_source_vertex_count"] = len(body.data.vertices)
    bridge["face_source_vertex_count"] = len(face_mesh.data.vertices)
    bridge["intermediate_ring_count"] = len(intermediate_rings)
    bridge["boundary_weights_copied_from_sources"] = True
    bridge["weighted_across_body_and_head"] = True
    bridge["bridge_edge_length_bounds_m"] = [bridge_min_edge, bridge_max_edge]
    return bridge



def mesh_edges(vertices, faces):
    return sorted({tuple(sorted((face[i], face[(i + 1) % len(face)])))
                   for face in faces for i in range(len(face))})


def clip_face_bib(face_mesh, cut_z):
    """Trim the ICT shoulder bib at the registered mid-neck plane, preserving keys."""
    old_mesh = face_mesh.data
    key_blocks = list(old_mesh.shape_keys.key_blocks)
    names = [key.name for key in key_blocks]
    coordinates = {key.name: [tuple(key.data[i].co) for i in range(len(key.data))]
                   for key in key_blocks}
    faces = [tuple(poly.vertices) for poly in old_mesh.polygons]
    clipped, clipped_faces = clip_shape_keys_at_plane(coordinates, faces, 2, cut_z)
    if len(clipped["Basis"]) < 3 or not clipped_faces:
        raise RuntimeError("registered neck plane removed the complete ICT head surface")
    new_mesh = bpy.data.meshes.new(old_mesh.name + ".mid_neck_trimmed")
    new_mesh.from_pydata(clipped["Basis"], [], clipped_faces)
    new_mesh.update()
    for material in old_mesh.materials:
        new_mesh.materials.append(material)
    for polygon in new_mesh.polygons:
        polygon.use_smooth = True
    old_properties = {key.name: (key.slider_min, key.slider_max, key.value, key.interpolation,
                                 key.mute, key.relative_key.name)
                      for key in key_blocks}
    face_mesh.data = new_mesh
    for name in names:
        block = face_mesh.shape_key_add(name=name, from_mix=False)
        for point, coordinate in zip(block.data, clipped[name]):
            point.co = coordinate
        minimum, maximum, value, interpolation, mute, _relative = old_properties[name]
        block.slider_min, block.slider_max, block.value = minimum, maximum, value
        block.interpolation, block.mute = interpolation, mute
    for name, properties in old_properties.items():
        relative_name = properties[-1]
        new_mesh.shape_keys.key_blocks[name].relative_key = new_mesh.shape_keys.key_blocks[relative_name]
    bpy.data.meshes.remove(old_mesh)
    if len(new_mesh.shape_keys.key_blocks) != len(names):
        raise RuntimeError("neck trim did not preserve every facial shape key")
    return len(coordinates["Basis"]) - len(clipped["Basis"])


def transfer_face(face_mesh, face_root, transform, rig, face_anchors, cut_z):
    source_world = face_mesh.matrix_world.copy()
    source_root = face_root.matrix_world.copy()
    face_mesh["registered_eye_centers"] = json.dumps({
        name: list(transform.apply(face_anchors[name])) for name in ("eye_l", "eye_r")
    })
    # Detach before editing key coordinates so Blender cannot compensate a
    # later parenting update by rewriting the object's transform.
    face_mesh.parent = None
    face_mesh.matrix_world.identity()
    # The fitted transform is in world coordinates. Transform every shape-key
    # coordinate as well as the Basis so independent expression deltas survive.
    for key in face_mesh.data.shape_keys.key_blocks:
        for point in key.data:
            source = source_world @ point.co
            target = transform.apply(tuple(source))
            point.co = Vector(target)
    basis = face_mesh.data.shape_keys.key_blocks["Basis"]
    for vertex, point in zip(face_mesh.data.vertices, basis.data):
        vertex.co = point.co
    trimmed_vertex_count = clip_face_bib(face_mesh, cut_z)
    face_mesh["mid_neck_trim_removed_vertices"] = trimmed_vertex_count
    group = face_mesh.vertex_groups.get("head") or face_mesh.vertex_groups.new(name="head")
    group.add(list(range(len(face_mesh.data.vertices))), 1.0, "REPLACE")
    modifier = face_mesh.modifiers.new("Human head articulation", "ARMATURE")
    modifier.object = rig
    modifier.use_deform_preserve_volume = True
    face_mesh.name = "Human.face"
    face_mesh.data.name = "Human.face.expression_surface"
    # Keep markers useful for rig inspection without allowing them to deform the mesh twice.
    face_mesh["assembly_scale"] = transform.scale
    face_mesh["assembly_anchor_names"] = ["eye_l", "eye_r", "neck"]
    return source_root


def key_pose(rig, bone_values, frame):
    for name, rotation in bone_values.items():
        bone = rig.pose.bones[name]
        bone.rotation_mode = "XYZ"
        bone.rotation_euler = rotation
        bone.keyframe_insert(data_path="rotation_euler", frame=frame, group=name)


def capture_pose_basis(rig, scene, frame):
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    return {bone.name: (bone.rotation_mode, bone.matrix_basis.copy()) for bone in rig.pose.bones}


def set_pose_basis(rig, pose, previous_quaternions):
    for bone in rig.pose.bones:
        _, basis = pose[bone.name]
        location, rotation, scale = basis.decompose()
        bone.rotation_mode = "QUATERNION"
        candidate = rotation.copy()
        previous = previous_quaternions.get(bone.name)
        if previous is not None:
            candidate = Quaternion(shortest_quaternion(tuple(previous), tuple(candidate)))
        bone.rotation_quaternion = candidate
        previous_quaternions[bone.name] = candidate.copy()
        bone.location = location
        bone.scale = scale


def key_pose_basis(rig, pose, frame, previous_quaternions):
    set_pose_basis(rig, pose, previous_quaternions)
    for bone in rig.pose.bones:
        bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=bone.name)
        bone.keyframe_insert(data_path="location", frame=frame, group=bone.name)
        bone.keyframe_insert(data_path="scale", frame=frame, group=bone.name)


def animate(rig, face_mesh, scene):
    reference_pose = capture_pose_basis(rig, scene, 2)
    scene.frame_set(2)
    bpy.context.view_layer.update()
    comparison_names = ("upperarm_l", "lowerarm_l", "hand_l",
                        "upperarm_r", "lowerarm_r", "hand_r")
    reference_matrices = {name: [list(row) for row in rig.pose.bones[name].matrix]
                          for name in comparison_names if rig.pose.bones.get(name)}
    neutral_pose = capture_pose_basis(rig, scene, 1)
    source_action = rig.animation_data.action if rig.animation_data else None
    if source_action:
        source_action.name = "Human.source_fitted_pose"
        source_action.use_fake_user = True
    rig.animation_data_clear()
    scene.frame_start, scene.frame_end = 1, 48
    previous_quaternions = {}
    for frame, pose in ((1, neutral_pose), (10, neutral_pose),
                        (17, reference_pose), (23, reference_pose),
                        (36, neutral_pose), (48, neutral_pose)):
        scene.frame_set(frame)
        key_pose_basis(rig, pose, frame, previous_quaternions)
    neutral_head = neutral_pose["head"][1].decompose()[1]
    head = rig.pose.bones.get("head")
    if head:
        for frame, yaw in ((31, 0.12), (36, 0.28), (44, 0.28), (48, 0.0)):
            scene.frame_set(frame)
            candidate = neutral_head @ Quaternion((0.0, 1.0, 0.0), yaw)
            previous = previous_quaternions.get("head")
            if previous is not None:
                candidate = Quaternion(shortest_quaternion(tuple(previous), tuple(candidate)))
            head.rotation_mode = "QUATERNION"
            head.rotation_quaternion = candidate
            previous_quaternions["head"] = candidate.copy()
            head.keyframe_insert(data_path="rotation_quaternion", frame=frame, group="head")
    rig["human_source_pose_frame"] = 2
    rig["human_reference_pose_matrices"] = json.dumps(reference_matrices, sort_keys=True)
    scene["human_reference_pose_frame"] = 19
    keys = face_mesh.data.shape_keys.key_blocks
    for frame, blink, jaw, viseme in ((1, 0.0, 0.0, 0.0), (37, 0.0, 0.0, 0.0),
                                      (39, 0.85, 0.0, 0.0), (41, 0.0, 0.0, 0.0),
                                      (43, 0.0, 0.28, 0.4), (45, 0.0, 0.08, 0.15),
                                      (48, 0.0, 0.0, 0.0)):
        scene.frame_set(frame)
        keys["eyeBlink_L"].value = blink
        keys["eyeBlink_R"].value = blink
        keys["jawOpen"].value = jaw
        keys["mouthFunnel"].value = viseme
        for name in ("eyeBlink_L", "eyeBlink_R", "jawOpen", "mouthFunnel"):
            keys[name].keyframe_insert(data_path="value", frame=frame, group="Face controls")
    scene.frame_set(1)
    for fcurve in (rig.animation_data.action.fcurves if rig.animation_data else []):
        for point in fcurve.keyframe_points:
            point.interpolation = "BEZIER"
    if face_mesh.data.shape_keys.animation_data:
        for fcurve in face_mesh.data.shape_keys.animation_data.action.fcurves:
            for point in fcurve.keyframe_points:
                point.interpolation = "BEZIER"


def point_camera(camera, target, position):
    camera.location = position
    camera.rotation_euler = (Vector(target) - camera.location).to_track_quat("-Z", "Y").to_euler()


def setup_studio(scene, output):
    for obj in list(bpy.data.objects):
        if obj.type in {"LIGHT", "CAMERA"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x, scene.render.resolution_y = 640, 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = str(output / "render.png")
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world.color = (0.17, 0.17, 0.18)
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.22, 0.22, 0.24, 1.0)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    cam_data = bpy.data.cameras.new("Human study camera")
    camera = bpy.data.objects.new("Human study camera", cam_data)
    scene.collection.objects.link(camera)
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 1.08
    scene.camera = camera
    for name, location, energy, size in (("Key softbox", (-2.4, -3.0, 3.1), 420.0, 3.0),
                                         ("Fill softbox", (2.5, -2.0, 1.8), 240.0, 2.5),
                                         ("Rim softbox", (0.0, 2.0, 2.6), 360.0, 2.0)):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.shape, data.size = energy, "DISK", size
        lamp = bpy.data.objects.new(name, data)
        scene.collection.objects.link(lamp)
        lamp.location = location
        lamp.rotation_euler = (Vector((0.0, -0.02, 1.42)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
    return camera


def render_views(scene, camera, output):
    scene.frame_set(1)
    camera.data.ortho_scale = 1.08
    for label, position in (("front", (0.0, -4.0, 1.43)),
                            ("quarter", (2.4, -3.8, 1.43)),
                            ("profile", (4.0, 0.0, 1.43))):
        point_camera(camera, (0.0, -0.01, 1.42), position)
        scene.render.filepath = str(output / f"assembled_{label}.png")
        bpy.ops.render.render(write_still=True)
    scene.frame_set(19)
    camera.data.ortho_scale = 1.25
    for label, position in (("fold", (0.0, -4.0, 1.43)),
                            ("fold-quarter", (2.4, -3.8, 1.43))):
        point_camera(camera, (0.0, -0.01, 1.42), position)
        scene.render.filepath = str(output / f"{label}.png")
        bpy.ops.render.render(write_still=True)
    scene.frame_set(1)


def surface_snapshot(mesh, scene, frame, minimum_vertices=1000):
    scene.frame_set(frame)
    evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = evaluated.to_mesh()
    coords = [tuple(evaluated.matrix_world @ v.co) for v in data.vertices]
    evaluated.to_mesh_clear()
    if len(coords) < minimum_vertices:
        raise RuntimeError(f"evaluated combined surface unexpectedly small: {len(coords)} vertices")
    return coords


def evaluated_world_vertices(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = evaluated.to_mesh()
    try:
        return [tuple(evaluated.matrix_world @ vertex.co) for vertex in data.vertices]
    finally:
        evaluated.to_mesh_clear()


def verify_and_write(blend_path, output, source_paths):
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    rig = bpy.data.objects.get("Human.rig")
    mesh = bpy.data.objects.get("Human.face")
    body = bpy.data.objects.get("Human.body")
    bridge = bpy.data.objects.get("Human.neck_transition")
    if not rig or not mesh or not body or not bridge:
        raise RuntimeError("saved file is missing the body, rig, face, or neck transition")
    body_masks = [modifier for modifier in body.modifiers if modifier.type == "MASK"]
    if not body_masks or any(not modifier.show_viewport or not modifier.show_render
                             or modifier.vertex_group != "body" for modifier in body_masks):
        raise RuntimeError("MPFB visible-skin mask is missing, disabled, or not bound to the body group")
    if len(mesh.data.shape_keys.key_blocks) != 54:
        raise RuntimeError("saved ICT face did not retain Basis plus all 53 expression keys")
    cut_z = float(body["human_head_trim_z"])
    face_z = [mesh.data.shape_keys.key_blocks["Basis"].data[i].co.z
              for i in range(len(mesh.data.vertices))]
    if min(face_z) < cut_z - 1e-5:
        raise RuntimeError("ICT head still contains geometry below the anatomical mid-neck trim")
    if not bridge.get("weighted_across_body_and_head") or not bridge.vertex_groups.get("head"):
        raise RuntimeError("saved neck bridge is missing blended head/body skinning")
    bridge_weight_sums = [sum(group.weight for group in vertex.groups)
                          for vertex in bridge.data.vertices]
    if min(bridge_weight_sums) < 0.999 or max(bridge_weight_sums) > 1.001:
        raise RuntimeError("saved neck bridge contains unnormalized armature weights")
    if len(mesh.data.shape_keys.key_blocks) != 54:
        raise RuntimeError("saved face lost expression channels")
    armature_modifiers = [modifier for modifier in mesh.modifiers if modifier.type == "ARMATURE"]
    if len(armature_modifiers) != 1 or mesh.parent is not None:
        raise RuntimeError("face must use exactly one armature modifier and no object parent")
    head_group = mesh.vertex_groups.get("head")
    weights = []
    for vertex in mesh.data.vertices:
        weights.extend(group.weight for group in vertex.groups if group.group == head_group.index)
    if len(weights) != len(mesh.data.vertices) or min(weights) < 0.999:
        raise RuntimeError("face vertices are not rigidly attached to the head bone")
    if mesh.data.shape_keys.key_blocks["Basis"].value != 0.0:
        raise RuntimeError("face Basis is not neutral")
    scene = bpy.context.scene
    source_action = bpy.data.actions.get("Human.source_fitted_pose")
    if source_action is None or not source_action.use_fake_user:
        raise RuntimeError("editable fitted source action was not retained with a fake user")
    if not source_action.fcurves:
        raise RuntimeError("retained fitted source action has no editable animation curves")
    source_matrices = json.loads(rig["human_reference_pose_matrices"])
    scene.frame_set(19)
    bpy.context.view_layer.update()
    pose_drift = {}
    for name, expected_values in source_matrices.items():
        expected = Matrix(expected_values)
        actual = rig.pose.bones[name].matrix
        drift = max(abs(expected[row][column] - actual[row][column])
                    for row in range(4) for column in range(4))
        pose_drift[name] = drift
        if drift > 1e-5:
            raise RuntimeError(f"fitted pose drift at frame 19 for {name}: {drift:.6g}")
    neutral = surface_snapshot(mesh, scene, 1)
    bent = surface_snapshot(body, scene, 19)
    turned = surface_snapshot(mesh, scene, 37)
    body_rest = surface_snapshot(body, scene, 1)
    bridge_rest = surface_snapshot(bridge, scene, 1, minimum_vertices=20)
    bridge_turned = surface_snapshot(bridge, scene, 37, minimum_vertices=20)
    if body_rest == bent or neutral == turned or bridge_rest == bridge_turned:
        raise RuntimeError("saved arm or head animation does not change its evaluated surface")
    bridge_motion = max((Vector(a) - Vector(b)).length for a, b in zip(bridge_rest, bridge_turned))
    if len([modifier for modifier in bridge.modifiers if modifier.type == "ARMATURE"]) != 1 or bridge.parent:
        raise RuntimeError("neck bridge must receive one armature deformation without object parenting")
    if not bridge.get("boundary_weights_copied_from_sources"):
        raise RuntimeError("neck bridge boundary weights were not copied from their source vertices")
    for label, source in (("body", body), ("face", mesh)):
        if int(bridge[f"{label}_source_vertex_count"]) != len(source.data.vertices):
            raise RuntimeError(f"{label} stored sample-index domain does not match source mesh topology")
        sample_indices = json.loads(bridge[f"{label}_boundary_indices"])
        bridge_indices = json.loads(bridge[f"bridge_{label}_boundary_indices"])
        if len(sample_indices) < 3 or len(sample_indices) != len(bridge_indices):
            raise RuntimeError(f"{label} neck boundary index correspondence is incomplete")
        if len(set(sample_indices)) != len(sample_indices) or len(set(bridge_indices)) != len(bridge_indices):
            raise RuntimeError(f"{label} neck boundary index correspondence contains duplicates")
    for modifier in bridge.modifiers:
        if modifier.type == "NODES":
            samples = [node for node in modifier.node_group.nodes if node.bl_idname == "GeometryNodeSampleIndex"]
            if len(samples) != 2 or any(node.domain != "POINT" for node in samples):
                raise RuntimeError("neck boundary tracking must sample both sources in the point-index domain")
    mask_modifiers = [modifier for modifier in body.modifiers if modifier.type == "MASK"]
    mask_states = [(modifier, modifier.show_viewport, modifier.show_render) for modifier in mask_modifiers]
    for modifier, _, _ in mask_states:
        modifier.show_viewport = False
        modifier.show_render = False
    bpy.context.view_layer.update()
    seam_gaps = {"body": [], "face": []}
    seam_pose_gaps = {}
    source_and_bridge = {"body": (body, "body"), "face": (mesh, "face")}
    try:
        for frame in (1, 19, 39, 44, 48):
            scene.frame_set(frame)
            bridge_coords = evaluated_world_vertices(bridge)
            frame_gaps = {}
            for side, (source_obj, label) in source_and_bridge.items():
                source_coords = evaluated_world_vertices(source_obj)
                source_indices = json.loads(bridge[f"{label}_boundary_indices"])
                bridge_indices = json.loads(bridge[f"bridge_{label}_boundary_indices"])
                if len(source_coords) != len(source_obj.data.vertices):
                    raise RuntimeError(f"{side} evaluation changed source vertex correspondence")
                gaps = correspondence_gaps(source_coords, bridge_coords, source_indices, bridge_indices)
                frame_gaps[side] = max(gaps)
                if frame == 1:
                    seam_gaps[side] = gaps
                if frame_gaps[side] > 5e-4:
                    raise RuntimeError(f"neck bridge separates from {side} boundary at frame {frame}: "
                                       f"{frame_gaps[side]:.6g} m")
            seam_pose_gaps[str(frame)] = frame_gaps
    finally:
        for modifier, viewport, render in mask_states:
            modifier.show_viewport, modifier.show_render = viewport, render
        bpy.context.view_layer.update()
    seam_gaps = {side: max(gaps) for side, gaps in seam_gaps.items()}
    seam_yaw_gaps = seam_pose_gaps["44"]
    scene.frame_set(1)
    body_sampler = bpy.data.objects.get("Human.neck_body_sampler")
    if body_sampler is None:
        raise RuntimeError("saved body boundary sampler is missing")
    body_full_rest = surface_snapshot(body_sampler, scene, 1)
    if len(body_full_rest) != len(body.data.vertices):
        raise RuntimeError("body sampler changed point-index correspondence during head-remnant audit")
    trim_height = float(body.get("human_head_trim_z"))
    body_group_names = {group.index: group.name for group in body.vertex_groups}
    remaining_head_z = []
    for vertex, point in zip(body.data.vertices, body_full_rest):
        weights = {body_group_names[group.group]: group.weight for group in vertex.groups
                   if group.group in body_group_names}
        is_head = (weights.get("head", 0.0) >= 0.15 or
                   any(weights.get(name, 0.0) >= 0.2 for name in
                       {"scalp", "helper-hair", "helper-l-eye", "helper-r-eye", "joint-head"}))
        if is_head and abs(point[0]) < 0.18 and abs(point[1]) < 0.18 \
                and point[2] > trim_height + 1e-3:
            remaining_head_z.append(point[2])
    trimmed_head_max_z = max(remaining_head_z, default=trim_height)
    if trimmed_head_max_z > trim_height + 1e-3:
        raise RuntimeError(f"generic head remains above the calibrated neck trim: {trimmed_head_max_z:.6f} m")
    eye_centers = json.loads(mesh["registered_eye_centers"])
    scene.frame_set(1)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh.evaluated_get(depsgraph)
    evaluated_mesh = evaluated.to_mesh()
    rest_coords = [evaluated.matrix_world @ vertex.co for vertex in evaluated_mesh.vertices]
    eye_indices = {}
    rest_centroids = {}
    for label, center_data in eye_centers.items():
        center = Vector(center_data)
        indices = [i for i, point in enumerate(rest_coords) if (point - center).length <= 0.022]
        if len(indices) < 3:
            evaluated.to_mesh_clear()
            raise RuntimeError(f"could not identify evaluated eye geometry near {label}")
        eye_indices[label] = indices
        rest_centroids[label] = sum((rest_coords[i] for i in indices), Vector()) / len(indices)
    evaluated.to_mesh_clear()
    scene.frame_set(39)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh.evaluated_get(depsgraph)
    evaluated_mesh = evaluated.to_mesh()
    turned_coords = [evaluated.matrix_world @ vertex.co for vertex in evaluated_mesh.vertices]
    head_pose = rig.pose.bones["head"]
    head_delta = head_pose.matrix @ head_pose.bone.matrix_local.inverted()
    eye_drift = {}
    for label, indices in eye_indices.items():
        actual = sum((turned_coords[i] for i in indices), Vector()) / len(indices)
        expected = head_delta @ rest_centroids[label]
        eye_drift[label] = (actual - expected).length
        if eye_drift[label] > 5e-4:
            evaluated.to_mesh_clear()
            raise RuntimeError(f"eye region drifted from the head bone by more than 0.5 mm: {label} {eye_drift[label]:.6g} m")
    evaluated.to_mesh_clear()
    keys = mesh.data.shape_keys.key_blocks
    changed = {}
    for name in ("eyeBlink_L", "eyeBlink_R", "jawOpen", "mouthFunnel"):
        scene.frame_set(1)
        for key in keys:
            key.value = 0.0
        keys[name].value = 0.65
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = mesh.evaluated_get(depsgraph)
        data = evaluated.to_mesh()
        changed[name] = max((data.vertices[i].co - mesh.data.shape_keys.key_blocks["Basis"].data[i].co).length
                            for i in range(len(data.vertices)))
        evaluated.to_mesh_clear()
        if changed[name] <= 1e-6:
            raise RuntimeError(f"facial control did not move evaluated geometry: {name}")
    for key in keys:
        key.value = 0.0
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    report = {
        "blend": str(blend_path), "inputs": source_paths,
        "reopened": True, "body_vertices": len(body.data.vertices),
        "face_vertices": len(mesh.data.vertices), "face_shape_keys": len(keys),
        "evaluated_face_vertices": len(neutral),
        "neck_transition_vertices": len(bridge.data.vertices),
        "neck_transition_geometry": "indexed from_pydata contours with arc-length zipper and four interpolated rings",
        "neck_transition_intermediate_rings": bridge.get("intermediate_ring_count"),
        "neck_transition_weight_sum_range": [min(bridge_weight_sums), max(bridge_weight_sums)],
        "neck_transition_boundary_vertices": {"body": bridge.get("body_boundary_vertices"),
                                               "face": bridge.get("face_boundary_vertices")},
        "neck_transition_max_seam_gap_m": seam_gaps,
        "neck_transition_max_seam_gap_head_yaw_m": seam_yaw_gaps,
        "neck_transition_max_seam_gap_fold_m": seam_pose_gaps["19"],
        "neck_transition_max_seam_gap_by_pose_m": seam_pose_gaps,
        "fitted_pose_matrix_drift_at_frame_19": pose_drift,
        "fitted_pose_matrix_drift_tolerance": 1e-5,
        "neck_transition_seam_check": "paired evaluated world-space source/bridge indices; 0.5 mm maximum",
        "previous_seam_metric_invalid": "nearest-any-vertex matching did not preserve source correspondence",
        "neck_transition_head_yaw_max_displacement_m": bridge_motion,
        "anchor_registration_scale": body.get("head_anchor_registration_scale"),
        "anchor_residual_m": json.loads(body["head_anchor_residual_m"]),
        "anchor_residual_max_m": 0.012,
        "eye_region_drift_tolerance_m": 0.0005,
        "visible_skin_mask": {modifier.name: {"group": modifier.vertex_group,
            "viewport": modifier.show_viewport, "render": modifier.show_render} for modifier in body_masks},
        "ict_bib_vertices_removed": mesh.get("mid_neck_trim_removed_vertices"),
        "ict_basis_min_z_m": min(vertex.co.z for vertex in mesh.data.shape_keys.key_blocks["Basis"].data),
        "bridge_edge_length_bounds_m": list(bridge.get("bridge_edge_length_bounds_m", [])),
        "generic_head_max_evaluated_z_m": trimmed_head_max_z,
        "calibrated_neck_trim_z_m": trim_height,
        "reopened_pose_surface_vertices": {"1": {"body": len(body_rest), "face": len(neutral)},
                                             "19": {"body": len(bent), "face": len(neutral)},
                                             "39": {"body": len(body_rest), "face": len(turned)}},
        "evaluated_surface_motion": {"body_neutral_to_fold_f19_max_vertex_displacement_m": max(
            (Vector(a) - Vector(b)).length for a, b in zip(body_rest, bent)),
            "face_neutral_to_head_turn_f39_max_vertex_displacement_m": max(
            (Vector(a) - Vector(b)).length for a, b in zip(neutral, turned))},
        "independent_expression_max_delta_m": changed,
        "eye_region_drift_from_head_bone_m": eye_drift,
        "face_armature_modifier_count": len(armature_modifiers),
        "face_has_object_parent": mesh.parent is not None,
        "neutral_keys_reset": True,
        "limitations": ["head/neck transition and arm deformation require visual inspection; no collision solver is applied"]
    }
    (output / "assembly-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    body_path, face_path, output_path = map(Path, args[:3])
    anchor_path = args[3] if len(args) > 3 and args[3] else None
    output_path.mkdir(parents=True, exist_ok=True)
    config = read_config(anchor_path)
    bpy.ops.wm.open_mainfile(filepath=str(body_path))
    body, rig = bpy.data.objects.get("Human.body"), bpy.data.objects.get("Human.rig")
    if body is None or rig is None or rig.data.bones.get("head") is None:
        raise RuntimeError("body input must provide Human.body and Human.rig with a head bone")
    bpy.context.scene.frame_set(1)
    body_targets = anchor_positions(config["body_anchors"])
    with bpy.data.libraries.load(str(face_path), link=False) as (source, target):
        if "HUMAN_FACE" not in source.collections:
            raise RuntimeError("face input has no HUMAN_FACE collection")
        target.collections = ["HUMAN_FACE"]
    face_collection = target.collections[0]
    bpy.context.scene.collection.children.link(face_collection)
    bpy.context.view_layer.update()
    face_root = bpy.data.objects.get("HumanFaceRoot")
    face_mesh = bpy.data.objects.get("ICT.head")
    if face_root is None or face_mesh is None or face_mesh.data.shape_keys is None:
        raise RuntimeError("face collection needs HumanFaceRoot and a shape-keyed ICT.head")
    if len(face_mesh.data.shape_keys.key_blocks) != 54:
        raise RuntimeError("face input must contain Basis plus 53 expression keys")
    face_mesh.data.shape_keys.animation_data_clear()
    for key in face_mesh.data.shape_keys.key_blocks:
        key.value = 0.0
    face_sources = anchor_positions(config["face_anchors"])
    transform = fit_similarity(face_sources, body_targets)
    require_reasonable_scale(transform.scale)
    anchor_residual = {name: (Vector(transform.apply(face_sources[name])) - Vector(body_targets[name])).length
                       for name in face_sources}
    anchor_residual = require_anchor_residuals(anchor_residual, 0.012)
    cut_z = body_targets["neck"][2] + config["trim_z_offset"]
    trim_body_head(body, cut_z)
    clay = create_clay("Neutral studio clay")
    body.data.materials.clear()
    body.data.materials.append(clay)
    face_mesh.data.materials.clear()
    face_mesh.data.materials.append(clay)
    transfer_face(face_mesh, face_root, transform, rig, face_sources, cut_z)
    neck_bridge = create_neck_bridge(body, face_mesh, rig, body_targets["neck"])
    for obj in list(face_collection.objects):
        if obj != face_mesh:
            bpy.data.objects.remove(obj, do_unlink=True)
    face_collection.name = "HUMAN_ASSEMBLED_FACE"
    body["human_head_trim_z"] = cut_z
    body["head_anchor_registration_scale"] = transform.scale
    body["head_anchor_residual_m"] = json.dumps(anchor_residual, sort_keys=True)
    animate(rig, face_mesh, bpy.context.scene)
    scene = bpy.context.scene
    camera = setup_studio(scene, output_path)
    render_views(scene, camera, output_path)
    # Motion frames are kept as source evidence and encoded by the outer CLI.
    frames = output_path / "motion-frames"
    frames.mkdir(exist_ok=True)
    scene.render.resolution_x, scene.render.resolution_y = 480, 540
    scene.render.resolution_percentage = 100
    camera.data.ortho_scale = 1.25
    point_camera(camera, (0.0, -0.01, 1.42), (0.0, -4.0, 1.43))
    for frame in range(1, 49, 2):
        scene.frame_set(frame)
        scene.render.filepath = str(frames / f"frame-{frame:03d}.png")
        bpy.ops.render.render(write_still=True)
    scene.render.resolution_x, scene.render.resolution_y = 640, 720
    scene.render.filepath = str(output_path / "assembled_front.png")
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path / "Human.blend"))
    verify_and_write(output_path / "Human.blend", output_path,
                     {"body": str(body_path), "face": str(face_path)})
    print("ASSEMBLY_COMPLETE", output_path)


if __name__ == "__main__":
    main()
