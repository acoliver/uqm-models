#!/usr/bin/env bash
set -eu
cd -- "${BASH_SOURCE[0]%/*}"
: "${UQM_3D_ROOT:?Set UQM_3D_ROOT to the existing Blender/tool environment}"
: "${UQM_BLENDER:=$UQM_3D_ROOT/blender/blender}"
export BLENDER_USER_RESOURCES="${BLENDER_USER_RESOURCES:-$UQM_3D_ROOT/blender_user}" TMPDIR="$PWD/.runtime" XDG_CACHE_HOME="$PWD/.runtime" XDG_CONFIG_HOME="$PWD/.runtime" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 LP_NUM_THREADS=2
blend=$1; shift
exec nice -n 10 "$UQM_BLENDER" -b --factory-startup --disable-autoexec "$blend" -t 2 --python-exit-code 2 "$@"
