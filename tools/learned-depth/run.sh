#!/bin/sh
# Use the same optional local PyTorch environment as the MapAnything smoke test.
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 5 ]; then
  echo 'Usage: run.sh KEYFRAMES_JSON OUTPUT_GLB [--registration REGISTERED_JSON] [INVENTORY_JSON]' >&2
  exit 2
fi
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH='' cd -- "$here/../.." && pwd)
cache="${XDG_CACHE_HOME:-$HOME/.cache}/video-to-3d"
python=${MAPANYTHING_PYTHON:-${MAPANYTHING_VENV:-$cache/mapanything-venv}/bin/python}
binary=${VIDEO_TO_3D_CLI:-"$root/target/release/video-to-3d"}
profile=${VIDEO_TO_3D_LEARNED_DEPTH:-int8}
case $profile in
  int8 | bf16 | da3-base | dvlt) ;;
  *)
    echo "VIDEO_TO_3D_LEARNED_DEPTH must be int8, bf16, da3-base or dvlt, not $profile" >&2
    exit 1
    ;;
esac
case ${VIDEO_TO_3D_LEARNED_WINDOWS:-0} in
  0 | 1) ;;
  *)
    echo "VIDEO_TO_3D_LEARNED_WINDOWS must be 0 or 1, not $VIDEO_TO_3D_LEARNED_WINDOWS" >&2
    exit 1
    ;;
esac
if [ ! -x "$python" ] && [ -n "${MAPANYTHING_PYTHON:-}" ]; then
  echo "MAPANYTHING_PYTHON names $python, which is not an executable file" >&2
  exit 1
fi
if [ ! -x "$python" ]; then
  echo "Local learned preview unavailable. Run scripts/setup_mapanything.sh to install the optional runtime." >&2
  exit 1
fi
if [ ! -x "$binary" ] && [ -n "${VIDEO_TO_3D_CLI:-}" ]; then
  echo "VIDEO_TO_3D_CLI names $binary, which is not an executable file" >&2
  exit 1
fi
if [ ! -x "$binary" ]; then
  echo 'Build the native CLI with cargo build --release -p video-to-3d-cli first.' >&2
  exit 1
fi
if [ "$profile" = dvlt ]; then
  export PYTHONPATH="$cache/dvlt-d9f1c0c4${PYTHONPATH:+:$PYTHONPATH}"
  if [ ! -d "$cache/dvlt-d9f1c0c4/dvlt" ]; then
    echo "Déjà View needs tools/learned-depth/setup-dvlt.sh." >&2
    exit 1
  fi
elif [ "$profile" = da3-base ]; then
  export PYTHONPATH="$cache/da3-3d835ec1${PYTHONPATH:+:$PYTHONPATH}"
  if [ ! -d "$cache/da3-3d835ec1/depth_anything_3" ]; then
    echo 'Depth Anything 3 Base needs tools/learned-depth/setup-da3.sh.' >&2
    exit 1
  fi
fi
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
windows=
if [ "${VIDEO_TO_3D_LEARNED_WINDOWS:-0}" = 1 ] && [ "${3:-}" = --registration ]; then
  windows=--windowed
fi
"$python" "$here/infer.py" "$1" "$scratch/grids.json" --profile "$profile" ${windows:+"$windows"} >&2
manifest=$1
output=$2
shift 2
"$binary" learned-surface "$manifest" "$scratch/grids.json" "$output" "$@"
