#!/bin/sh
# The inference-only DA3 path shares the MapAnything runtime. Skip training,
# point-cloud visualization, web server and Gaussian rasterizer dependencies.
set -eu
cache="${XDG_CACHE_HOME:-$HOME/.cache}/video-to-3d"
python=${MAPANYTHING_PYTHON:-${MAPANYTHING_VENV:-$cache/mapanything-venv}/bin/python}
dest="$cache/da3-3d835ec1"
if [ ! -x "$python" ]; then
  echo "Set up the shared runtime using scripts/setup_mapanything.sh first." >&2
  exit 1
fi
if [ ! -d "$dest/depth_anything_3" ]; then
  uv pip install --python "$python" --target "$dest" --no-deps "addict==2.4.0" \
    "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
fi
PYTHONPATH="$dest" "$python" -c 'from depth_anything_3.model.da3 import DepthAnything3Net; from safetensors.torch import load_model'
