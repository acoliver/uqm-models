#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "${BASH_SOURCE[0]%/*}/.." && pwd)
: "${UQM_3D_ROOT:?Set UQM_3D_ROOT to the existing Blender/tool environment}"
: "${UQM_SOURCE_ROOT:?Set UQM_SOURCE_ROOT to M/characters/commander/source}"
BLENDER=${UQM_BLENDER:-$UQM_3D_ROOT/blender/blender}
SPEECH="$UQM_SOURCE_ROOT/tailored_speech_01/Commander_Speaking.blend"
HAIR_SCENE=${UQM_HAIR_SCENE:-$UQM_SOURCE_ROOT/hair_01/Commander_Hair.blend}
HAIR_LIBRARY=${UQM_HAIR_LIBRARY:-$UQM_SOURCE_ROOT/hair_01/append/Commander_Hair_Collection.blend}
OUT=${1:-"$PWD/append_test.blend"}
"$BLENDER" -b --factory-startup --disable-autoexec "$SPEECH" -t 2 --python-exit-code 2 --python "$HERE/append/append_hair.py" -- --lib "$HAIR_LIBRARY" --save "$OUT"
"$BLENDER" -b --factory-startup --disable-autoexec "$OUT" -t 2 --python-exit-code 2 --python "$HERE/scripts/print_matrices.py"
"$BLENDER" -b --factory-startup --disable-autoexec "$HAIR_SCENE" -t 2 --python-exit-code 2 --python "$HERE/scripts/print_matrices.py"
