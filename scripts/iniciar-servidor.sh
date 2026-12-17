#!/usr/bin/env bash
# Inicia la API de procesamiento (puerto 8080 por defecto).
# Variables: NUBE_HOST, NUBE_PUERTO, NUBE_DATOS, NUBE_DISPOSITIVO (ver README).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python -c "import nube._nucleo" 2>/dev/null; then
  echo "Primero compila el proyecto: ./scripts/compilar.sh" >&2
  exit 1
fi
export NUBE_DATOS="${NUBE_DATOS:-$PWD/datos}"
exec .venv/bin/python -m nube.servidor
