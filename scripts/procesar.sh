#!/usr/bin/env bash
# Procesa un video con el servidor (API) desde la terminal, sin el cliente web.
#
#   ./scripts/procesar.sh <video> [carpeta-de-salida]
#
# Sube el video por fragmentos, sigue el avance, acepta las máscaras automáticas
# y descarga malla.glb, malla.ply, nube.glb y nube.ply en la carpeta de salida
# (por defecto resultados/<nombre-del-video>/).
#
# Requisitos: el servidor en marcha (./scripts/iniciar-servidor.sh), curl y jq.
# Variable opcional: NUBE_API_URL (por defecto http://127.0.0.1:8080).
set -euo pipefail

if [[ $# -lt 1 || ! -f "$1" ]]; then
  echo "Uso: $0 <video> [carpeta-de-salida]" >&2
  exit 1
fi
video=$1
nombre=$(basename "${video%.*}")
salida=${2:-"$(dirname "$0")/../resultados/$nombre"}
api=${NUBE_API_URL:-http://127.0.0.1:8080}
for programa in curl jq sha256sum; do
  command -v "$programa" >/dev/null || { echo "Falta '$programa'." >&2; exit 1; }
done
curl -fsS "$api/health" >/dev/null || { echo "No responde la API en $api. Inicia ./scripts/iniciar-servidor.sh" >&2; exit 1; }

# La sesión guarda la cookie que identifica al dueño del trabajo.
sesion=$(mktemp -d)
trap 'rm -rf "$sesion"' EXIT
peticion() { curl -fsS -b "$sesion/cookies" -c "$sesion/cookies" -H 'X-Capture: 1' "$@"; }

# 1. Crear el trabajo y subir el video en fragmentos de 4 MiB.
tamano=$(stat -c %s "$video")
huella=$(sha256sum "$video" | cut -d' ' -f1)
trabajo=$(peticion -H 'Content-Type: application/json' \
  --data "{\"size\":$tamano,\"digest\":\"$huella\"}" "$api/jobs" | jq -er .id)
echo "Trabajo $trabajo"
desplazamiento=0
while (( desplazamiento < tamano )); do
  dd if="$video" of="$sesion/fragmento" bs=4M count=1 iflag=skip_bytes skip="$desplazamiento" status=none
  desplazamiento=$(peticion -X PATCH -H "Upload-Offset: $desplazamiento" \
    --data-binary @"$sesion/fragmento" "$api/jobs/$trabajo/video" | jq -er .offset)
  printf '\rSubiendo: %d %%' $(( 100 * desplazamiento / tamano ))
done
echo
peticion -X POST "$api/jobs/$trabajo/submit" >/dev/null

# 2. Seguir el avance consultando el estado; imprime cada cambio.
esperar() {  # espera hasta que la etapa sea una de las indicadas y la devuelve
  local anterior="" estado etapa linea
  while true; do
    estado=$(peticion "$api/jobs/$trabajo")
    etapa=$(jq -r .stage <<<"$estado")
    linea=$(jq -r '.stage + (if .progress != null and (.stage == "reconstructing" or .stage == "meshing")
                             then " " + (.progress|tostring) + " %" else "" end)' <<<"$estado")
    [[ "$linea" != "$anterior" ]] && echo "  $linea" >&2 && anterior=$linea
    for objetivo in "$@"; do
      [[ "$etapa" == "$objetivo" ]] && { echo "$estado"; return; }
    done
    sleep 2
  done
}
fallo() { echo "Error: $(jq -r '.error // "sin detalle"' <<<"$1")" >&2; exit 1; }

estado=$(esperar review failed recapture)
[[ $(jq -r .stage <<<"$estado") == review ]] || fallo "$estado"
jq -r '"  Cámaras: \(.calibration.registered)/\(.calibration.selected), error \(.calibration.reprojection_px*100|round/100) px"' <<<"$estado" >&2

# 3. Aceptar las máscaras automáticas y generar nube y malla.
peticion -X POST "$api/jobs/$trabajo/continue" >/dev/null
estado=$(esperar done failed recapture)
[[ $(jq -r .stage <<<"$estado") == done ]] || fallo "$estado"

# 4. Descargar los resultados.
mkdir -p "$salida"
intento=$(jq -r .attempt <<<"$estado")
for archivo in malla.glb malla.ply nube.glb nube.ply; do
  peticion "$api/jobs/$trabajo/artifacts/$archivo?attempt=$intento" -o "$salida/$archivo"
done
jq -r '"Listo: \(.triangles) triángulos, \(.points) puntos"' <<<"$estado"
echo "Resultados en $(realpath "$salida")"
echo "Para verlos: abre el cliente web y usa «Abrir modelo 3D» con malla.glb o nube.glb."
