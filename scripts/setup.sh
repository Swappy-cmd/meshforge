#!/usr/bin/env bash
# Creates MeshForge's isolated environment. Touches nothing outside this folder.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

command -v uv >/dev/null || { echo "uv not found: https://docs.astral.sh/uv/"; exit 1; }

# Python 3.12: 3.13/3.14 have no wheels for parts of the geometry stack.
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  fastapi "uvicorn[standard]" python-multipart pydantic httpx lxml \
  numpy scipy trimesh manifold3d shapely networkx rtree pillow \
  open3d pytest pytest-asyncio

echo
echo "Done. Next:"
echo "  ./mf doctor      # check GPU / models / geometry stack"
echo "  ./mf serve       # http://127.0.0.1:8765"
