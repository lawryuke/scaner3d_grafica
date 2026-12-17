# API de procesamiento

Un solo puerto (8080 por defecto) recibe el video, informa del avance con Server-Sent Events (SSE) y entrega la nube. Las rutas y los nombres de los campos son los mismos que en la API de ProbeSDF, para que el cliente web funcione sin cambios de protocolo.

**Reglas:**

- Las peticiones que modifican datos (POST, PATCH, PUT, DELETE) deben llevar `X-Capture: 1`; si no, la respuesta es 403.
- Al crear un trabajo, el servidor entrega la cookie `capture_owner`. Reenvíala en las demás peticiones: cada cookie solo ve sus propios trabajos (los demás responden 404).
- Los errores se devuelven como `{"error": "mensaje"}`.

## Rutas

| Método y ruta | Datos y resultado |
|---|---|
| `GET /health` | `{"service", "status", "cuda"}` |
| `POST /jobs` | JSON `{"size": bytes, "digest": sha256-hex}`. Devuelve 201 con el estado (`id`, `offset`) y la cookie. Sin límite de tamaño; responde 507 si no cabe en el disco. |
| `PATCH /jobs/{id}/video` | Fragmento binario de hasta 4 MiB con la cabecera `Upload-Offset`. Devuelve `{"offset"}`. Ante 409, consulta el trabajo y reanuda desde `offset`. |
| `POST /jobs/{id}/submit` | Con el archivo completo, encola la preparación (`mode: "preparar"`). |
| `GET /jobs` · `GET /jobs/{id}` | Historial del propietario o estado de un trabajo. |
| `GET /jobs/{id}/events` | SSE: cada cambio de estado como `data: {...}`. Admite `Last-Event-ID`. Se cierra en `review`, `done`, `failed` o `recapture`. |
| `GET /jobs/{id}/frames` | Vistas extraídas del video, en cualquier etapa: `[{name, seconds, registered, mask}]`. `registered` es `null` hasta calibrar; `mask` indica si ya tiene silueta. |
| `GET /jobs/{id}/frames/{nombre}` | Miniatura JPEG de la vista; con silueta, el fondo aparece oscurecido. |
| `GET /jobs/{id}/views` | En revisión: nombres de las vistas (`["000003.png", ...]`). |
| `GET /jobs/{id}/views/{nombre}/image` · `/mask` | Imagen rectificada o máscara PNG. |
| `PUT /jobs/{id}/views/{nombre}/mask` | PNG corregido del mismo tamaño (blanco = objeto). |
| `GET` · `PUT /jobs/{id}/box` | Caja `{"center": [x,y,z], "radius": r, "projections": {...}}`. PUT acepta `{"center", "radius"}` o `{"auto": true}`. |
| `POST /jobs/{id}/continue` | Confirma la revisión y encola la nube densa y la malla (`mode: "nube"`). |
| `POST /jobs/{id}/retry` | Tras un fallo: vuelve a la revisión. Con `?lean=1` reintenta con el perfil ligero. |
| `GET /jobs/{id}/artifacts/{nombre}?attempt=n` | Vistas previas publicadas (`dispersa.glb` tras calibrar, `parcial-{n}.glb` con los primeros n mapas de profundidad, `nube.glb`) y, en `done`: `nube.ply`, `nube.glb`, `malla.ply` y `malla.glb`. |
| `DELETE /jobs/{id}` | Elimina el trabajo (409 mientras se procesa). |

## Estado de un trabajo

| Campo | Significado |
|---|---|
| `stage` | `uploading` → `queued` → `starting` → `extracting` → `calibrating` → `segmenting` → `review` → `queued` → `starting` → `reconstructing` → `meshing` → `publishing` → `done`. También `failed` (error técnico, se puede reintentar) y `recapture` (hay que grabar otra toma). |
| `mode` | Fase en cola: `preparar`, `nube` o `ligero`. |
| `attempt` | Número de ejecución; los artefactos se piden con este número. |
| `progress` | Porcentaje de la etapa actual cuando se conoce (`segmenting`, `reconstructing`); `null` si no. |
| `detail` | Sub-paso en curso (p. ej. `Mapa de profundidad 12 de 47 (CUDA)`). |
| `log` | Últimas líneas de salida del proceso (COLMAP y avisos), como mucho una actualización por segundo. |
| `failedStage` | En `failed` o `recapture`: etapa en la que se detuvo. |
| `stageSince`, `now` | Inicio de la etapa actual y hora del servidor (segundos Unix), para mostrar el tiempo transcurrido. |
| `preview` | Artefacto que el visor debe mostrar. |
| `points`, `triangles` | Puntos de la nube y triángulos de la malla. |
| `calibration` | `{registered, selected, matching, reprojection_px}` tras calibrar. |
| `error`, `warning` | Mensajes para el usuario. |
| `stageSeconds`, `denseSeconds`, `meshSeconds`, `peakProcessRamMiB` | Tiempos y memoria. |

## Ejemplo con Bash

```bash
set -e
api=http://127.0.0.1:8080
video=/ruta/objeto.mp4
sesion=$(mktemp -d)
size=$(stat -c %s "$video")
digest=$(sha256sum "$video" | cut -d' ' -f1)
job=$(curl -fsS -c "$sesion/cookies" -H 'X-Capture: 1' -H 'Content-Type: application/json' \
  --data "{\"size\":$size,\"digest\":\"$digest\"}" "$api/jobs" | jq -er .id)

offset=0
while (( offset < size )); do
  dd if="$video" of="$sesion/fragmento" bs=4M count=1 iflag=skip_bytes skip="$offset" status=none
  offset=$(curl -fsS -b "$sesion/cookies" -X PATCH -H 'X-Capture: 1' -H "Upload-Offset: $offset" \
    --data-binary @"$sesion/fragmento" "$api/jobs/$job/video" | jq -er .offset)
done
curl -fsS -b "$sesion/cookies" -H 'X-Capture: 1' -X POST "$api/jobs/$job/submit"
curl -NsS -b "$sesion/cookies" "$api/jobs/$job/events"          # espera la etapa review

curl -fsS -b "$sesion/cookies" -H 'X-Capture: 1' -X POST "$api/jobs/$job/continue"
curl -NsS -b "$sesion/cookies" "$api/jobs/$job/events"          # espera la etapa done
intento=$(curl -fsS -b "$sesion/cookies" "$api/jobs/$job" | jq .attempt)
curl -f -b "$sesion/cookies" "$api/jobs/$job/artifacts/malla.ply?attempt=$intento" -o malla.ply
curl -f -b "$sesion/cookies" "$api/jobs/$job/artifacts/nube.ply?attempt=$intento" -o nube.ply
```
