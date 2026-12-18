#!/usr/bin/env bash
# Servidor 1: recibe los videos que envía el celular (puerto 8090) y los deja en recibidos/.
# Variables: NUBE_RECEPTOR_HOST, NUBE_RECEPTOR_PUERTO, NUBE_RECIBIDOS.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
  echo "Primero compila el proyecto: ./scripts/compilar.sh" >&2
  exit 1
fi
exec .venv/bin/python -m nube.receptor
