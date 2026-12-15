"""Remove small disconnected pieces (floating slivers left by marching cubes) from a .glb.

blender -b -P tools/drop_fragments.py -- <in.glb> <out.glb> [min_fraction]

Connectivity is measured on positions: glTF splits vertices along UV seams, so vertices at the
same position count as one point. Every connected piece with fewer than min_fraction (default
0.01) of the mesh's points is deleted. Materials, UVs and textures are kept.
"""
import sys

import bmesh
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
min_fraction = float(argv[2]) if len(argv) > 2 else 0.01

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
removed = 0
for obj in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    # one node per distinct position
    key_of = [tuple(round(c, 6) for c in v.co) for v in bm.verts]
    ids = {}
    node = [ids.setdefault(k, len(ids)) for k in key_of]
    parent = list(range(len(ids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in bm.edges:
        a, b = find(node[e.verts[0].index]), find(node[e.verts[1].index])
        if a != b:
            parent[a] = b
    size = {}
    for n in range(len(ids)):
        r = find(n)
        size[r] = size.get(r, 0) + 1
    points = len(ids)
    doomed = [v for v in bm.verts if size[find(node[v.index])] < min_fraction * points]
    if doomed:
        bmesh.ops.delete(bm, geom=doomed, context="VERTS")
        bm.to_mesh(obj.data)
        removed += len(doomed)
    pieces = sum(1 for r in size if size[r] < min_fraction * points)
    bm.free()
    print(f"{obj.name}: {points} points in {len(size)} pieces, removed {pieces} small pieces ({len(doomed)} verts)")
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB")
print(f"wrote {dst}, removed {removed} vertices in small pieces")
