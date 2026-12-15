"""CPU-only Hunyuan3D-2mini shape generation for the Ur-Quan concept.

Usage: gen_shape.py <input.png> <out.glb> [steps] [octree_resolution] [turbo|base]
"""
import os
import sys
import time

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "hy3d"))
from hy3dgen.rembg import BackgroundRemover  # noqa: E402
from hy3dgen.shapegen import (  # noqa: E402
    DegenerateFaceRemover,
    FaceReducer,
    FloaterRemover,
    Hunyuan3DDiTFlowMatchingPipeline,
)

src, out = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
octree = int(sys.argv[4]) if len(sys.argv) > 4 else 256
variant = sys.argv[5] if len(sys.argv) > 5 else "turbo"
model_source = os.environ.get("UQM_HY3D_MODEL_DIR", "tencent/Hunyuan3D-2mini")

torch.set_num_threads(12)
t0 = time.time()

image = Image.open(src).convert("RGB")
rgba = BackgroundRemover()(image)
rgba.save(os.path.splitext(out)[0] + "_input_rgba.png")
print(f"[{time.time()-t0:6.1f}s] background removed", flush=True)

subfolder = "hunyuan3d-dit-v2-mini-turbo" if variant == "turbo" else "hunyuan3d-dit-v2-mini"
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    model_source,
    subfolder=subfolder,
    variant="fp16",
    device="cpu",
    dtype=torch.float32,
)
if variant == "turbo":
    try:
        pipe.enable_flashvdm(topk_mode="merge")
        # enable_flashvdm() swaps in a turbo VAE that defaults to fp16; CPU needs fp32.
        pipe.vae.to(dtype=torch.float32)
        print("flashvdm decoder enabled", flush=True)
    except Exception as exc:  # FlashVDM is optional; fall back to the dense decoder.
        print(f"flashvdm unavailable on CPU: {exc!r}", flush=True)
print(f"[{time.time()-t0:6.1f}s] pipeline loaded ({subfolder})", flush=True)

mesh = pipe(
    image=rgba,
    num_inference_steps=steps,
    octree_resolution=octree,
    num_chunks=8000,
    generator=torch.manual_seed(12345),
    output_type="trimesh",
)[0]
print(f"[{time.time()-t0:6.1f}s] raw mesh: {len(mesh.vertices)} verts {len(mesh.faces)} faces", flush=True)

mesh = FloaterRemover()(mesh)
mesh = DegenerateFaceRemover()(mesh)
mesh = FaceReducer()(mesh, max_facenum=200000)
mesh.export(out)
print(f"[{time.time()-t0:6.1f}s] saved {out}: {len(mesh.vertices)} verts {len(mesh.faces)} faces", flush=True)
