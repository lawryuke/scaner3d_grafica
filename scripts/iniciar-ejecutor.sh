#!/usr/bin/env bash
# Ejecutor: procesa cada video de recibidos/ mostrando cada paso, y deja
# malla.obj, nube.xyz (y PLY/GLB) en resultados/<nombre>/.
#
#   ./scripts/iniciar-ejecutor.sh              # vigila recibidos/
#   ./scripts/iniciar-ejecutor.sh video.mp4    # procesa un video y termina
#   ./scripts/iniciar-ejecutor.sh --ligero     # menor resolución (útil sin GPU)
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python -c "import nube._nucleo" 2>/dev/null; then
  echo "Primero compila el proyecto: ./scripts/compilar.sh" >&2
  exit 1
fi
exec .venv/bin/python -m nube.ejecutor "$@"
