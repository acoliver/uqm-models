"""Sprite-registered, flush inset console in final world millimetres."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOP = -170.75
CENTER = np.array((270.0, 520.0))
RADII = np.array((455.0, 300.0))


class _Mesh:
    def __init__(self):
        self.v, self.f, self.rgb, self.metal = [], [], [], []

    def add(self, vertices, faces, color, metal):
        base = len(self.v)
        vertices = np.asarray(vertices, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        self.v.extend(vertices.tolist())
        self.f.extend((faces + base).tolist())
        self.rgb.extend([color] * len(vertices))
        self.metal.extend([metal] * len(vertices))

    def ellipse(self, center, radii, y, color, metal=0.0, sides=160):
        angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
        rim = np.column_stack((center[0] + radii[0] * np.cos(angles),
                               np.full(sides, y), center[1] + radii[1] * np.sin(angles)))
        vertices = np.vstack((np.array([[center[0], y, center[1]]]), rim))
        faces = np.array([(0, (i + 1) % sides + 1, i + 1) for i in range(sides)], dtype=np.int32)
        self.add(vertices, faces, color, metal)

    def band(self, center, outer, inner, y, color, metal=0.0, sides=160):
        angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
        rings = [np.column_stack((center[0] + radii[0] * np.cos(angles),
                                  np.full(sides, y), center[1] + radii[1] * np.sin(angles)))
                 for radii in (outer, inner)]
        faces = []
        for i in range(sides):
            j = (i + 1) % sides
            faces.extend(((i, sides + j, j), (i, sides + i, sides + j)))
        self.add(np.vstack(rings), faces, color, metal)

    def support_island(self, center, radii, hole, sides=96):
        angles = np.linspace(0., 2. * np.pi, sides, endpoint=False)
        outer = np.column_stack((center[0] + radii[0] * np.cos(angles),
                                 np.full(sides, TOP), center[1] + radii[1] * np.sin(angles)))
        inner = np.column_stack((center[0] + hole[0] * np.cos(angles),
                                 np.full(sides, TOP), center[1] + hole[1] * np.sin(angles)))
        faces = []
        for i in range(sides):
            j = (i + 1) % sides
            faces.extend(((i, sides + j, j), (i, sides + i, sides + j)))
        self.add(np.vstack((outer, inner)), faces, (13, 12, 18), .08)

    def key_tile(self, center, radii, colors, metal):
        outer = np.asarray(radii)
        middle = outer * .78
        inner = outer * .56
        self.band(center, outer, middle, TOP, colors[0], metal, 64)
        self.band(center, middle, inner, TOP, colors[1], metal + .08, 64)
        self.ellipse(center, inner, TOP, colors[2], min(1., metal + .12), 64)

    def annular_sector(self, center, inner, outer, start, end, color, metal, steps=4):
        angles = np.linspace(start, end, steps + 1)
        rings = []
        for radii in (outer, inner):
            rings.append(np.column_stack((center[0] + radii[0] * np.cos(angles),
                                          np.full(len(angles), TOP - 2.),
                                          center[1] + radii[1] * np.sin(angles))))
        faces = []
        count = len(angles)
        for i in range(steps):
            j = i + 1
            faces.extend(((i, count + i, j), (count + i, count + j, j)))
        self.add(np.vstack(rings), faces, color, metal)


def build():
    """Return renderer arrays (v, f, rgb, metal) in the registered world frame."""
    m = _Mesh()
    m.ellipse(CENTER, RADII, TOP - 13.0, (30, 17, 34), .12)
    m.band(CENTER, RADII, RADII - (42.0, 29.0), TOP, (80, 43, 76), .24)
    m.band(CENTER, RADII - (42.0, 29.0), RADII - (55.0, 40.0), TOP - 1.0, (55, 29, 53), .18)
    m.ellipse(CENTER, RADII - (58.0, 43.0), TOP - 4.0, (10, 10, 16), .08)

    red_center = np.array((315., 566.))
    gold_center = np.array((435., 449.))
    m.support_island(red_center, np.array((112., 78.)), np.array((62., 40.)), sides=64)
    m.support_island(gold_center, np.array((103., 79.)), np.array((50., 46.)), sides=64)
    # The left elbow also lands on the console plane in both native studies.
    m.ellipse(np.array((656., 214.)), np.array((42., 38.)), TOP, (13, 12, 18), .08, 64)

    gold, ivory, teal = (190, 143, 73), (232, 216, 178), (151, 190, 188)
    inner, outer = np.array((285., 157.)), np.array((365., 224.))
    arc_start, arc_end = .14 * np.pi, .86 * np.pi
    pitch = (arc_end - arc_start) / 22
    gutter = .0075
    for i in range(22):
        start = arc_start + i * pitch + gutter * .5
        end = arc_start + (i + 1) * pitch - gutter * .5
        color = (teal, ivory, gold)[i % 3]
        m.annular_sector(CENTER, inner, outer, start, end, color, .88, steps=4)

    m.key_tile(red_center, np.array((62., 40.)),
               ((100, 20, 31), (173, 49, 53), (222, 94, 80)), .78)
    m.key_tile(gold_center, np.array((50., 46.)),
               ((116, 79, 39), teal, (233, 219, 188)), .92)

    return {"v": np.asarray(m.v, dtype=np.float32),
            "f": np.asarray(m.f, dtype=np.int32),
            "rgb": np.asarray(m.rgb, dtype=np.uint8),
            "metal": np.asarray(m.metal, dtype=np.float32)}


def save():
    mesh = build()
    np.savez_compressed(HERE / "fitted.npz", **mesh)
    return mesh
