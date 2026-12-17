#!/usr/bin/env bash
# Crea el entorno de Python y compila el núcleo C++/CUDA (nube._nucleo).
#
# Variables opcionales:
#   CUDAHOSTCXX   compilador C++ que usará nvcc (por defecto g++-13 si existe)
#   NUBE_CUDA=0   compila solo la versión CPU
set -euo pipefail
cd "$(dirname "$0")/.."

# nvcc solo acepta ciertas versiones de gcc; g++-13 funciona con CUDA 12 y 13.
if [[ -z "${CUDACXX:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
  export CUDACXX=/usr/local/cuda/bin/nvcc
fi
if [[ -z "${CUDAHOSTCXX:-}" ]] && command -v g++-13 >/dev/null; then
  export CUDAHOSTCXX=$(command -v g++-13)
fi

[[ -x .venv/bin/python ]] || uv venv --python 3.11 .venv

opciones=()
[[ "${NUBE_CUDA:-1}" == 0 ]] && opciones+=(-Ccmake.define.NUBE_CUDA=OFF)

uv pip install --python .venv/bin/python --reinstall-package nube "${opciones[@]}" -e ".[dev]"
.venv/bin/python -c "from nube import nucleo; print(nucleo.descripcion())"
