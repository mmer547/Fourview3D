#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if ! python3 -c 'import cv2, PIL, numpy, scipy, skimage, trimesh, manifold3d' >/dev/null 2>&1; then
  if [ ! -d .venv ]; then python3 -m venv .venv; fi
  . .venv/bin/activate
  if [ ! -f .venv/.fourview-ready ] || [ fourview/requirements.txt -nt .venv/.fourview-ready ] || ! python -c 'import manifold3d' >/dev/null 2>&1; then
    python -m pip install -r fourview/requirements.txt
    touch .venv/.fourview-ready
  fi
fi
if [ "$#" -eq 0 ]; then set -- serve; fi
exec python3 -m fourview "$@"
