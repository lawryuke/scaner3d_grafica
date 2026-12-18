#!/usr/bin/env bash
# Ve en ESTE equipo (p. ej. la laptop) un resultado procesado en el PC, por Tailscale.
#
#   ./scripts/ver.sh <ip-tailscale-del-pc>                   lista los videos procesados
#   ./scripts/ver.sh <ip-tailscale-del-pc> <nombre>          descarga y abre malla.obj
#   ./scripts/ver.sh <ip-tailscale-del-pc> <nombre> nube     descarga y abre nube.xyz
#
# En el PC debe estar en marcha ./scripts/iniciar-receptor.sh (puerto 8090).
# Los archivos se guardan en descargas/<nombre>/. Requiere curl y el visor (make -C visor).
# Variable opcional: NUBE_RECEPTOR_PUERTO (8090).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 ]]; then
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi
base="http://$1:${NUBE_RECEPTOR_PUERTO:-8090}"
curl -fsS --max-time 5 "$base/health" >/dev/null \
  || { echo "No responde el receptor en $base. ¿Está iniciado en el PC y Tailscale conectado?" >&2; exit 1; }

if [[ $# -lt 2 ]]; then
  echo "Videos procesados en $1 (del más reciente al más antiguo):"
  curl -fsS "$base/resultados" | python3 -c '
import json, sys
lista = json.load(sys.stdin)["resultados"]
for r in lista:
    print("  %-30s %s" % (r["nombre"], " ".join(r["archivos"])))
if not lista:
    print("  (ninguno todavía)")'
  exit 0
fi

nombre=$2
case "${3:-malla}" in
  malla) archivo=malla.obj ;;
  nube)  archivo=nube.xyz ;;
  *)     archivo=$3 ;;  # también malla.ply, nube.ply, ...
esac
[[ -x visor/visor ]] || make -C visor
mkdir -p "descargas/$nombre"
destino="descargas/$nombre/$archivo"
echo "Descargando $archivo de $nombre…"
curl -f --progress-bar "$base/resultados/$nombre/$archivo" -o "$destino.tmp" \
  || { rm -f "$destino.tmp"; echo "No existe $nombre/$archivo en el PC. Lista: ./scripts/ver.sh $1" >&2; exit 1; }
mv "$destino.tmp" "$destino"
echo "Guardado en $(realpath "$destino")"
exec ./visor/visor "$destino"
