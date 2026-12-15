"""Shrink a .glb by re-encoding its opaque PNG textures as JPEG; geometry is left untouched.

python tools/slim_glb.py <in.glb> <out.glb> [quality]

JPEG is a core glTF 2.0 image format, so every glTF importer (Godot, Blender, three.js) reads
the result. Images with any transparency stay PNG (hair, lashes). JPEGs are written without
chroma subsampling because glTF packs roughness and metallic into separate colour channels.
"""
import io
import json
import struct
import sys

from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
quality = int(sys.argv[3]) if len(sys.argv) > 3 else 92

data = open(src, "rb").read()
magic, version, _ = struct.unpack("<III", data[:12])
assert magic == 0x46546C67 and version == 2, "not a glTF 2.0 binary"
jlen, jtype = struct.unpack("<II", data[12:20])
gltf = json.loads(data[20:20 + jlen])
off = 20 + jlen
blen, btype = struct.unpack("<II", data[off:off + 8])
binary = data[off + 8:off + 8 + blen]

views = gltf["bufferViews"]
replace = {}
for img in gltf.get("images", []):
    if "bufferView" not in img or img.get("mimeType") != "image/png":
        continue
    vi = img["bufferView"]
    v = views[vi]
    raw = binary[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]
    im = Image.open(io.BytesIO(raw))
    if im.mode in ("RGBA", "LA", "P") and im.convert("RGBA").getchannel("A").getextrema()[0] < 255:
        continue
    out = io.BytesIO()
    im.convert("RGB").save(out, "JPEG", quality=quality, subsampling=0, optimize=True)
    replace[vi] = out.getvalue()
    img["mimeType"] = "image/jpeg"

# rebuild the binary chunk view by view, keeping 4-byte alignment
new = bytearray()
for i, v in enumerate(views):
    start = v.get("byteOffset", 0)
    chunk = replace.get(i, binary[start:start + v["byteLength"]])
    while len(new) % 4:
        new.append(0)
    v["byteOffset"] = len(new)
    v["byteLength"] = len(chunk)
    new += chunk
while len(new) % 4:
    new.append(0)
gltf["buffers"][0]["byteLength"] = len(new)

js = json.dumps(gltf, separators=(",", ":")).encode()
js += b" " * ((4 - len(js) % 4) % 4)
total = 12 + 8 + len(js) + 8 + len(new)
with open(dst, "wb") as f:
    f.write(struct.pack("<III", 0x46546C67, 2, total))
    f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
    f.write(struct.pack("<II", len(new), 0x004E4942) + bytes(new))
print(f"{src}: {len(data) / 1e6:.1f} MB -> {total / 1e6:.1f} MB ({len(replace)} textures to JPEG)")
