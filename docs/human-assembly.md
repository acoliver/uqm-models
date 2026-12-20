# Human head/body assembly

**Historical result: rejected. Never use or recommend this cut-and-bridge method.** The bridge passed its null-boundary seam check, but the assembled neck and shoulder transition failed visual review. A zero seam gap and clean boundary measurement do not establish a visually acceptable surface. See the [Commander human study](commander-study.md) for the current continuous-transfer evidence and its limitations.

The retained CLI reference below documents the rejected experiment and its checks. It does not describe the recommended full-image workflow.

`tools/human_assembly/cli.py` registers a shape-keyed ICT face to the MPFB body using left eye, right eye, and anatomical neck anchors. The registration is a proper rotation plus uniform scale and translation. Assembly rejects a scale outside 0.65–1.45 and any anatomical anchor residual above 12 mm, which bounds gross stretch and registration error before any neck geometry is built. Reopened eye-region motion is checked to 0.5 mm against the posed head bone.

The MPFB `body` vertex group is the visible-skin mask. Its `MASK` modifier remains enabled in the saved assembly; helper and joint groups are not made visible as a way to recover vertex correspondence. The input head must contain Basis plus 53 expression keys. The registered ICT surface is clipped at the body neck-anchor height using one Basis-derived edge topology and per-key edge interpolation. The clip deletes the shoulder bib below the anatomical mid-neck plane and does not fill the cut with a cap. All shape-key names and relative-key relationships are retained.

The neck transition is built only between the resulting body and face boundary contours. It copies the source boundary weights, interpolates interior weights, and rejects a bridge edge longer than 0.09 m. Seam validation uses paired source/bridge indices in evaluated poses; a zero seam gap alone is not an anatomy or surface-quality pass.

## Focused checks

Run the pure geometry and registration tests with:

```sh
python3 -m pytest -q tests/test_human_assembly_structural.py tests/test_human_assembly_neck.py tests/test_human_assembly_registration.py
```

Run the real Blender build with `BLENDER_USER_RESOURCES` set to the project's `tmp/3d/blender_user`, `--threads 2`, and a fresh output directory. The CLI writes the reopened blend, audit, front/quarter/profile renders, and motion frames. Inspect the assembled head/torso montage and the reopened neutral, fold (frame 19), and head-turn (frame 39) views. The generated clay output is intentionally non-photoreal.
