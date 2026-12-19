#!/bin/sh
# Optional inference overlay. Keep the existing CUDA build of PyTorch and
# the other providers' environments intact. No training or demo services.
set -eu
cache="${XDG_CACHE_HOME:-$HOME/.cache}/video-to-3d"
python=${MAPANYTHING_PYTHON:-${MAPANYTHING_VENV:-$cache/mapanything-venv}/bin/python}
dest="$cache/dvlt-d9f1c0c4"
if [ ! -x "$python" ]; then
  echo "Set up the shared runtime using scripts/setup_mapanything.sh first." >&2
  exit 1
fi
# The upstream geometry module imports Open3D (including its visualization
# and dataset modules) even when only the depth and camera heads are used.
uv pip install --python "$python" --target "$dest" --no-deps \
  "dvlt @ git+https://github.com/nv-tlabs/dvlt.git@d9f1c0c481eea8b6a399b507b30c9f484e99fd69" \
  accelerate==1.8.1 pydantic==2.12.4 pydantic-core==2.41.5 typing-inspection annotated-types \
  rich markdown-it-py mdurl pygments open3d==0.19.0 dash==4.5.2 configargparse addict \
  pyquaternion retrying flask werkzeug itsdangerous blinker nest_asyncio plotly narwhals \
  janus websockets h5py scikit-learn threadpoolctl joblib pandas python-dateutil pytz
