"""Write one clip as a skinned GLB whose morph shapes carry what joints alone lose, and read it back.

A frame is a joint state (position, xyzw quaternion, uniform scale per joint, all global) and the final skin in metres.
glTF applies morph shapes before the joints, so each frame's correction is taken back through its blended joint matrix.
"""
import numpy as np
import pygltflib as gl

FLOAT, UBYTE, UINT = gl.FLOAT, gl.UNSIGNED_BYTE, gl.UNSIGNED_INT
WIDTH = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}
DTYPE = {FLOAT: np.float32, UBYTE: np.uint8, UINT: np.uint32}


def rotation(q):
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def multiply(a, b):
    """Quaternion product a * b, xyzw."""
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv), aw * bw - (av * bv).sum(-1, keepdims=True)], -1)


def matrices(state):
    m = np.zeros((*state.shape[:-1], 4, 4))
    m[..., :3, :3] = rotation(state[..., 3:7]) * state[..., 7, None, None]
    m[..., :3, 3] = state[..., :3]
    m[..., 3, 3] = 1
    return m


def local(state, parents):
    """Joint states relative to their parents."""
    out = state.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            out[:, j, 7] = state[:, j, 7] / state[:, p, 7]
            out[:, j, :3] = np.einsum("fji,fj->fi", rotation(state[:, p, 3:7]), state[:, j, :3] - state[:, p, :3]) / state[:, p, 7:8]
            out[:, j, 3:7] = multiply(state[:, p, 3:7] * [-1, -1, -1, 1], state[:, j, 3:7])
    for f in range(1, len(out)):  # neighbouring keys take the short way round
        out[f, :, 3:7] *= np.where((out[f, :, 3:7] * out[f - 1, :, 3:7]).sum(-1, keepdims=True) < 0, -1, 1)
    return out


def blended(weights, state, bind):
    return np.einsum("vj,jab->vab", weights, matrices(state) @ np.linalg.inv(matrices(bind)))


def normals(vertices, faces):
    """Area-weighted unit normals per vertex."""
    out = np.zeros_like(vertices)
    corners = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    for k in range(3):
        np.add.at(out, faces[:, k], corners)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def write(path, faces, weights, parents, bind, rest, times, states, skins, shapes=4, joint_names=None):
    """Write a clip and return the largest omitted per-vertex correction in metres."""
    faces, weights, parents = np.asarray(faces), np.asarray(weights, float), list(parents)
    bind, rest = np.asarray(bind, float), np.asarray(rest, float)
    times, states, skins = np.asarray(times, float), np.asarray(states, float), np.asarray(skins, float)
    if weights.ndim != 2 or weights.shape[0] != len(rest) or not len(weights):
        raise ValueError("weights must have one row per rest vertex")
    if not np.isfinite(weights).all() or (weights < 0).any() or (weights.sum(1) <= 0).any():
        raise ValueError("weights must be finite, nonnegative and have positive row sums")
    if (weights > 0).sum(1).max() > 4 or len(parents) >= 256:
        raise ValueError("glTF supports at most four influences per vertex and 255 joints")
    if faces.ndim != 2 or faces.shape[1] != 3 or (faces < 0).any() or (faces >= len(rest)).any():
        raise ValueError("faces must contain valid triangle vertex indices")
    if rest.ndim != 2 or rest.shape[1] != 3 or bind.shape != (len(parents), 8):
        raise ValueError("rest and bind must have shapes (vertices, 3) and (joints, 8)")
    if states.ndim != 3 or states.shape[1:] != bind.shape or skins.shape != (len(times), len(rest), 3):
        raise ValueError("states and skins must contain one correctly shaped mesh frame per time")
    if len(times) != len(states) or not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("times must be nonempty and strictly increasing")
    if not np.isfinite(np.concatenate([bind.ravel(), rest.ravel(), times.ravel(), states.ravel(), skins.ravel()])).all():
        raise ValueError("clip data must be finite")
    if np.any(np.linalg.norm(bind[:, 3:7], axis=1) <= 1e-12) or np.any(np.linalg.norm(states[:, :, 3:7], axis=2) <= 1e-12):
        raise ValueError("joint rotations must be nonzero quaternions")
    if joint_names is not None and len(joint_names) != len(parents):
        raise ValueError("joint_names must have one name per joint")
    deltas = []
    for state, skin in zip(states, skins):
        m = blended(weights, state, bind)
        deltas.append(np.linalg.solve(m[:, :3, :3], (skin - m[:, :3, 3])[..., None])[..., 0] - rest)
    deltas = np.array(deltas)
    u, s, basis = np.linalg.svd(deltas.reshape(len(deltas), -1), full_matrices=False)
    count = min(shapes, int((s > 1e-9 * max(s[0], 1e-30)).sum()))
    keys = u[:, :count] * s[:count]
    # Blender clamps shape weights to 0..1, so each shape starts from its lowest use and the base mesh takes up that part.
    # The mesh's default weights then give the rest shape back.
    low, size = keys.min(0), np.ptp(keys, axis=0)
    keys, at_rest = (keys - low) / size, np.clip(-low / size, 0, 1)
    targets = (basis[:count] * size[:, None]).reshape(count, len(rest), 3)
    base = rest + np.tensordot(low, basis[:count].reshape(count, len(rest), 3), axes=1)
    left = np.linalg.norm(rest + deltas - base - np.einsum("fk,kvc->fvc", keys, targets), axis=2).max()

    doc, blob = gl.GLTF2(asset=gl.Asset(version="2.0", generator="uqm humanoid export")), bytearray()

    def add(data, kind, component, target=None, bounds=False):
        data = np.ascontiguousarray(data, dtype=DTYPE[component])
        flat = data.reshape(-1, WIDTH[kind])
        blob.extend(b"\0" * (-len(blob) % 4))
        doc.bufferViews.append(gl.BufferView(buffer=0, byteOffset=len(blob), byteLength=data.nbytes, target=target))
        blob.extend(data.tobytes())
        doc.accessors.append(gl.Accessor(bufferView=len(doc.bufferViews) - 1, componentType=component, count=len(flat), type=kind,
                                         min=flat.min(0).tolist() if bounds else None, max=flat.max(0).tolist() if bounds else None))
        return len(doc.accessors) - 1

    # glTF always stores four joints per vertex, also for a skeleton with fewer.
    padded = np.pad(weights, ((0, 0), (0, max(0, 4 - weights.shape[1]))))
    order = np.argsort(-padded, axis=1, kind="stable")[:, :4]
    share = np.take_along_axis(padded, order, 1)
    share = share / share.sum(1, keepdims=True)
    order = np.where(share > 0, order, 0)
    # The base normal is fitted with the shapes, because no frame needs to have every weight at zero.
    turned = []
    for state, skin in zip(states, skins):
        back = np.einsum("vba,vb->va", blended(weights, state, bind)[:, :3, :3], normals(skin, faces))
        turned.append(back / np.maximum(np.linalg.norm(back, axis=1, keepdims=True), 1e-30))
    if count:
        fitted = np.linalg.lstsq(np.c_[np.ones(len(keys)), keys], np.array(turned).reshape(len(keys), -1), rcond=None)[0]
        fitted = fitted.reshape(count + 1, len(rest), 3)
        # glTF wants a unit base normal; scaling a vertex's shapes with it keeps every direction.
        fitted = fitted / np.maximum(np.linalg.norm(fitted[0], axis=1), 1e-6)[None, :, None]
        normal, normal_targets = fitted[0], fitted[1:]
    else:
        normal, normal_targets = normals(rest, faces), []
    array = gl.ARRAY_BUFFER
    primitive = gl.Primitive(
        attributes=gl.Attributes(POSITION=add(base, "VEC3", FLOAT, array, True), NORMAL=add(normal, "VEC3", FLOAT, array),
                                 JOINTS_0=add(order, "VEC4", UBYTE, array), WEIGHTS_0=add(share, "VEC4", FLOAT, array)),
        indices=add(faces, "SCALAR", UINT, gl.ELEMENT_ARRAY_BUFFER),
        targets=[{"POSITION": add(t, "VEC3", FLOAT, array, True), "NORMAL": add(n, "VEC3", FLOAT, array)}
                 for t, n in zip(targets, normal_targets)])
    doc.meshes.append(gl.Mesh(primitives=[primitive], weights=[float(w) for w in at_rest]))
    keyed = local(np.asarray(states, float), parents)
    at_bind = local(np.asarray(bind, float)[None], parents)[0]
    for j in range(len(parents)):
        doc.nodes.append(gl.Node(
            name=str(joint_names[j]) if joint_names is not None else f"joint{j}",
            translation=at_bind[j, :3].tolist(), rotation=at_bind[j, 3:7].tolist(),
            scale=[float(at_bind[j, 7])] * 3, children=[k for k, p in enumerate(parents) if p == j]))
    doc.skins.append(gl.Skin(joints=list(range(len(parents))), inverseBindMatrices=add(
        np.linalg.inv(matrices(bind)).transpose(0, 2, 1), "MAT4", FLOAT)))
    doc.nodes.append(gl.Node(name="body", mesh=0, skin=0))
    clip = gl.Animation(name="clip")
    clock = add(times, "SCALAR", FLOAT, bounds=True)

    def channel(node, path_name, data, kind):
        clip.samplers.append(gl.AnimationSampler(input=clock, output=add(data, kind, FLOAT), interpolation="LINEAR"))
        clip.channels.append(gl.AnimationChannel(sampler=len(clip.samplers) - 1, target=gl.AnimationChannelTarget(node=node, path=path_name)))

    for j in range(len(parents)):
        channel(j, "translation", keyed[:, j, :3], "VEC3")
        channel(j, "rotation", keyed[:, j, 3:7], "VEC4")
        channel(j, "scale", np.repeat(keyed[:, j, 7:8], 3, axis=1), "VEC3")
    if count:
        channel(len(parents), "weights", keys, "SCALAR")
    doc.animations.append(clip)
    doc.scenes.append(gl.Scene(nodes=[j for j, p in enumerate(parents) if p < 0] + [len(parents)]))
    doc.scene = 0
    doc.buffers.append(gl.Buffer(byteLength=len(blob)))
    doc.set_binary_blob(bytes(blob))
    doc.save_binary(str(path))
    return float(left)


def read(path):
    """A function giving the file's skin in metres at a time, using only what the file holds."""
    doc = gl.GLTF2().load_binary(str(path))
    blob = doc.binary_blob()

    def data(index):
        a = doc.accessors[index]
        start = doc.bufferViews[a.bufferView].byteOffset + (a.byteOffset or 0)
        values = np.frombuffer(blob, DTYPE[a.componentType], a.count * WIDTH[a.type], start)
        return values.reshape(-1, WIDTH[a.type]).astype(float)

    body = next(n for n in doc.nodes if n.mesh is not None)
    part, skin = doc.meshes[body.mesh].primitives[0], doc.skins[body.skin]
    rest, joints, share = data(part.attributes.POSITION), data(part.attributes.JOINTS_0).astype(int), data(part.attributes.WEIGHTS_0)
    targets = [data(t["POSITION"] if isinstance(t, dict) else t.POSITION) for t in part.targets]
    straight = data(part.attributes.NORMAL)
    bends = [data(t["NORMAL"] if isinstance(t, dict) else t.NORMAL) for t in part.targets]
    inverse = data(skin.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
    parent = {c: i for i, n in enumerate(doc.nodes) for c in n.children or []}
    clip = doc.animations[0]
    tracks = {(c.target.node, c.target.path): (data(clip.samplers[c.sampler].input)[:, 0], data(clip.samplers[c.sampler].output))
              for c in clip.channels}

    def sample(node, name, time, default):
        if (node, name) not in tracks:
            return np.asarray(default, float)
        clock, values = tracks[node, name]
        values = values.reshape(len(clock), -1)
        k = int(np.clip(np.searchsorted(clock, time) - 1, 0, max(len(clock) - 2, 0)))
        if len(clock) == 1:
            return values[0]
        x = float(np.clip((time - clock[k]) / (clock[k + 1] - clock[k]), 0, 1))
        a, b = values[k], values[k + 1]
        if name == "rotation":
            cos = a @ b
            b, cos = (-b, -cos) if cos < 0 else (b, cos)
            angle = np.arccos(min(cos, 1.0))
            if angle > 1e-6:
                return (np.sin((1 - x) * angle) * a + np.sin(x * angle) * b) / np.sin(angle)
        return (1 - x) * a + x * b

    def skin_at(time, want_normals=False):
        world = {}

        def place(i):
            if i not in world:
                n = doc.nodes[i]
                state = np.r_[sample(i, "translation", time, n.translation), sample(i, "rotation", time, n.rotation),
                              sample(i, "scale", time, n.scale)[0]]
                world[i] = place(parent[i]) @ matrices(state) if i in parent else matrices(state)
            return world[i]

        m = np.stack([place(i) for i in skin.joints]) @ inverse
        node = doc.nodes.index(body)
        keys = sample(node, "weights", time, doc.meshes[body.mesh].weights or [])
        if want_normals:
            n = straight + sum((w * t for w, t in zip(keys, bends)), np.zeros_like(rest))
            linear = np.einsum("vk,vkab->vab", share, m[joints])[:, :3, :3]
            n = np.linalg.solve(linear.transpose(0, 2, 1), n[..., None])[..., 0]
            return n / np.linalg.norm(n, axis=1, keepdims=True)
        v = rest + sum((w * t for w, t in zip(keys, targets)), np.zeros_like(rest))
        return np.einsum("vk,vkab,vb->va", share, m[joints], np.c_[v, np.ones(len(v))])[:, :3]

    return skin_at


def check():
    """A bent, scaled two-joint tube with a bulge no joint can make must survive the file."""
    rng = np.random.default_rng(0)
    around, up = np.meshgrid(np.arange(16), np.arange(21), indexing="ij")
    angle, y = around.ravel() * np.pi / 8, up.ravel() / 20
    rest = np.c_[.1 * np.cos(angle), y, .1 * np.sin(angle)]
    i = lambda a, b: (a % 16) * 21 + b
    faces = np.array([t for a in range(16) for b in range(20) for t in
                      ((i(a, b), i(a, b + 1), i(a + 1, b)), (i(a + 1, b), i(a, b + 1), i(a + 1, b + 1)))])
    second = np.clip((y - .4) / .2, 0, 1)
    weights = np.c_[1 - second, second]
    bind = np.array([[0, 0, 0, 0, 0, 0, 1, 1.], [0, .5, 0, 0, 0, 0, 1, 1.]])
    bulge = np.exp(-((y - .5) / .1) ** 2)[:, None] * rest * [1, 0, 1]
    times = np.linspace(0, 1, 6)

    def frame(t):
        bend = 1.4 * t
        state = np.array([[.2 * t, 0, 0, 0, np.sin(.3 * t), 0, np.cos(.3 * t), 1.1],
                          [0, 0, 0, np.sin(bend / 2), 0, 0, np.cos(bend / 2), 1.1]])
        state[1, 3:7] = multiply(state[0, 3:7], state[1, 3:7])
        state[1, :3] = state[0, :3] + rotation(state[0, 3:7]) @ [0, .55, 0]
        m = blended(weights, state, bind)
        v = rest + .5 * t * bulge
        return state, np.einsum("vab,vb->va", m[:, :3, :3], v) + m[:, :3, 3]

    states, skins = zip(*(frame(t) for t in times))
    left = write("tmp/export_check/tube.glb", faces, weights, [-1, 0], bind, rest, times, np.array(states), np.array(skins))
    skin_at = read("tmp/export_check/tube.glb")
    on = max(np.linalg.norm(skin_at(t) - s, axis=1).max() for t, s in zip(times, skins))
    between = max(np.linalg.norm(skin_at(t) - frame(t)[1], axis=1).max() for t in (.1, .5, .9))
    write("tmp/export_check/tube_plain.glb", faces, weights, [-1, 0], bind, rest, times, np.array(states), np.array(skins), shapes=0)
    plain = np.linalg.norm(read("tmp/export_check/tube_plain.glb")(1.) - skins[-1], axis=1).max()
    print(f"left out {1000 * left:.4f} mm, on keys {1000 * on:.4f} mm, between keys {1000 * between:.4f} mm, without shapes {1000 * plain:.1f} mm")
    angle = lambda path, t, s: np.degrees(np.arccos(np.clip((read(path)(t, True) * normals(s, faces)).sum(1), -1, 1)))
    shaded = max(np.percentile(angle("tmp/export_check/tube.glb", t, s), 95) for t, s in zip(times, skins))
    flat = np.percentile(angle("tmp/export_check/tube_plain.glb", 1., skins[-1]), 95)
    print(f"normals off p95 {shaded:.2f} degrees, without shapes {flat:.2f}")
    np.savez("tmp/export_check/tube_expected.npz", times=times, skins=np.array(skins), between=np.array([frame(.5)[1]]))
    assert on < 1e-5 and between < 1e-3 and plain > .01 and shaded < flat


if __name__ == "__main__":
    check()
