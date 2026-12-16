# Append Commander hair to a compatible rig copy

The sibling `append/` directory contains the hair collection appender and its helper. The external character import supplies the target scene. This recipe does not include the hair library or any source blend.

Set the external workspace roots and run Blender against a disposable copy of the rig:

```sh
export UQM_3D_ROOT=/path/to/external/3d-toolchain
export UQM_SOURCE_ROOT="$PWD/characters/commander/source"
BLENDER=${UQM_BLENDER:-$UQM_3D_ROOT/blender/blender}
RECIPE_ROOT=$PWD
"$BLENDER" -b "$UQM_SOURCE_ROOT/Commander_Speaking.blend" \
  --python-exit-code 2 \
  --python "$RECIPE_ROOT/recipes/commander/hair_01/append/append_hair.py" \
  -- --lib "$UQM_SOURCE_ROOT/hair_01/append/Commander_Hair_Collection.blend" \
     --save "$UQM_SOURCE_ROOT/hair_01/Commander_Speaking_with_hair.blend"
```

The target must contain `ICT.head` with material `skin`, `Commander.NativeRig`, bone `DEF-spine.006`, and the expected 23,087 head vertices. The script appends collection `Commander.Hair`, parents it to the head bone using the target scene's frame-1 transforms, adds a scalp mask attribute and inserts the tint node group into the head skin material. It stops if an object named `Commander.Hair` is already present. Use a fresh working copy if it must be run again.

The hair is rigidly attached to the head bone and does not follow face shape keys. The original local trial used Blender 4.5.15 LTS and verified world-matrix follow at frames 1, 61 and 161; rerun `scripts/test_append.sh` against the current library and scene before relying on that check. The original hair build uses cached strands unless `regen` is passed. Its observed generator parameters are recorded in `docs/recipes.md`.

Scripts are character-specific: they encode Commander object names, a fixed head topology and a hand-authored hairline. They are retained as useful source recipes, not a retargetable hair system.
