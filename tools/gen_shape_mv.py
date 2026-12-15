"""CPU-only Hunyuan3D-2mv (multi-view) shape generation in bfloat16.

Usage: gen_shape_mv.py <views_dir> <out.glb> [steps] [octree_resolution]

<views_dir> holds front.png / left.png / back.png / right.png (any subset).
The model is built directly in bf16 and filled one tensor at a time from the
safetensors file, so peak RAM stays near the bf16 model size (~5 GB) instead of
fp32 model + fp16 checkpoint (~15 GB).
"""
import os
import sys
import time

import torch
import yaml
from PIL import Image
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "hy3d"))
from hy3dgen.rembg import BackgroundRemover  # noqa: E402
from hy3dgen.shapegen import (  # noqa: E402
    DegenerateFaceRemover,
    FaceReducer,
    FloaterRemover,
    Hunyuan3DDiTFlowMatchingPipeline,
)
from hy3dgen.shapegen.pipelines import instantiate_from_config  # noqa: E402
from hy3dgen.shapegen.utils import smart_load_model  # noqa: E402

views_dir, out = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
octree = int(sys.argv[4]) if len(sys.argv) > 4 else 256

DTYPE = torch.bfloat16
MODEL_PATH, SUBFOLDER = "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"
torch.set_num_threads(12)
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)


rembg = BackgroundRemover()
images = {}
for view in ("front", "left", "back", "right"):
    path = os.path.join(views_dir, f"{view}.png")
    if os.path.exists(path):
        rgba = rembg(Image.open(path).convert("RGB"))
        rgba.save(os.path.splitext(out)[0] + f"_{view}_rgba.png")
        images[view] = rgba
log(f"background removed for views: {list(images)}")

config_path, ckpt_path = smart_load_model(MODEL_PATH, subfolder=SUBFOLDER, use_safetensors=True, variant="fp16")
ckpt_path = ckpt_path.replace(".ckpt", ".safetensors")
with open(config_path) as f:
    config = yaml.safe_load(f)

torch.set_default_dtype(DTYPE)
parts = {name: instantiate_from_config(config[name]) for name in ("model", "vae", "conditioner")}
torch.set_default_dtype(torch.float32)
image_processor = instantiate_from_config(config["image_processor"])
scheduler = instantiate_from_config(config["scheduler"])

state = {name: module.state_dict() for name, module in parts.items()}
loaded, skipped = 0, []
with safe_open(ckpt_path, framework="pt") as f:
    for key in f.keys():
        name = key.split(".")[0]
        sub = key[len(name) + 1:]
        target = state.get(name, {}).get(sub)
        if target is None:
            skipped.append(key)
            continue
        target.copy_(f.get_tensor(key))
        loaded += 1
log(f"loaded {loaded} tensors in bf16, skipped {len(skipped)} (e.g. {skipped[:3]})")
del state

pipe = Hunyuan3DDiTFlowMatchingPipeline(
    vae=parts["vae"],
    model=parts["model"],
    scheduler=scheduler,
    conditioner=parts["conditioner"],
    image_processor=image_processor,
    device="cpu",
    dtype=DTYPE,
    from_pretrained_kwargs=dict(
        model_path=MODEL_PATH, subfolder=SUBFOLDER, use_safetensors=True, variant="fp16", dtype=DTYPE, device="cpu"
    ),
)
pipe.enable_flashvdm(topk_mode="merge")
pipe.vae.to(dtype=DTYPE)  # enable_flashvdm swaps in an fp16 turbo VAE
log(f"pipeline loaded ({SUBFOLDER}, {DTYPE})")

mesh = pipe(
    image=images,
    num_inference_steps=steps,
    octree_resolution=octree,
    num_chunks=8000,
    generator=torch.manual_seed(12345),
    output_type="trimesh",
)[0]
log(f"raw mesh: {len(mesh.vertices)} verts {len(mesh.faces)} faces")

mesh = FloaterRemover()(mesh)
mesh = DegenerateFaceRemover()(mesh)
mesh = FaceReducer()(mesh, max_facenum=200000)
mesh.export(out)
log(f"saved {out}: {len(mesh.vertices)} verts {len(mesh.faces)} faces")
