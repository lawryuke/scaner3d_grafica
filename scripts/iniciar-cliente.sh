#!/usr/bin/env bash
# Sirve el cliente web ya compilado (puerto 5173) y reenvía la API a NUBE_API_URL.
set -euo pipefail
cd "$(dirname "$0")/../cliente"
if [[ ! -x node_modules/.bin/vite || ! -f dist/index.html ]]; then
  echo "Ejecuta: npm --prefix cliente ci && npm --prefix cliente run build" >&2
  exit 1
fi
exec node_modules/.bin/vite preview
