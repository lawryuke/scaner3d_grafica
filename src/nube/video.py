"""Etapa 1: extraer del video las vistas nítidas y distintas.

1. ``ffprobe`` valida el archivo (pista de video, duración, resolución).
2. ``ffmpeg`` decodifica a ``fps`` fotogramas por segundo y los reduce a
   ``lado_max`` píxeles, respetando la orientación del teléfono.
3. De cada par de fotogramas se conserva el más nítido (varianza del
   laplaciano) y se descartan los que casi no cambian respecto al anterior.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from nube.config import ConfigVideo
from nube.eventos import ErrorCaptura

# Solo se aceptan archivos locales y contenedores de video comunes (MP4/MOV, MKV, WebM).
_SEGURIDAD = ["-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm"]


def inspeccionar(video: Path) -> dict:
    """Lee duración y tamaño del video con ffprobe."""
    try:
        salida = subprocess.check_output(
            ["ffprobe", "-v", "error", *_SEGURIDAD, "-select_streams", "v:0",
             "-show_streams", "-show_format", "-of", "json", str(video)]
        )
    except subprocess.CalledProcessError as exc:
        raise ErrorCaptura("No se pudo leer el video. Sube un MP4, MOV o WebM reproducible.") from exc
    info = json.loads(salida)
    if not info.get("streams"):
        raise ErrorCaptura("El archivo debe contener una pista de video.")
    pista = info["streams"][0]
    return {
        "ancho": int(pista["width"]),
        "alto": int(pista["height"]),
        "duracion": float(info.get("format", {}).get("duration", 0) or 0),
    }


def decodificar(video: Path, destino: Path, cfg: ConfigVideo) -> list[Path]:
    """Guarda los fotogramas como PNG numerados (000001.png, ...)."""
    destino.mkdir(parents=True, exist_ok=True)
    maximo = int(cfg.duracion_max_s * cfg.fps) + 1
    filtro = f"fps={cfg.fps},scale={cfg.lado_max}:{cfg.lado_max}:force_original_aspect_ratio=decrease"
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *_SEGURIDAD, "-threads", "2",
             "-i", str(video), "-map", "0:v:0", "-an", "-vf", filtro,
             "-frames:v", str(maximo), str(destino / "%06d.png")],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise ErrorCaptura("No se pudo decodificar el video. Sube un MP4, MOV o WebM reproducible.") from exc
    return sorted(destino.glob("*.png"))


def miniatura(ruta: Path) -> np.ndarray:
    """Versión pequeña en gris, suficiente para medir nitidez y cambios."""
    gris = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if gris is None:
        raise ErrorCaptura("No se pudo decodificar una vista del video.")
    return cv2.resize(gris, (160, 120), interpolation=cv2.INTER_AREA)


def nitidez(imagen: np.ndarray) -> float:
    """Varianza del laplaciano: valores altos indican bordes definidos."""
    return float(cv2.Laplacian(imagen, cv2.CV_32F).var())


def seleccionar(candidatos: list[Path], cfg: ConfigVideo) -> list[dict]:
    """Conserva las vistas nítidas y distintas; borra el resto del disco."""
    elegidas: list[dict] = []
    anterior = None
    for inicio in range(0, len(candidatos), 2):
        grupo = [(nitidez(m := miniatura(r)), r, m) for r in candidatos[inicio:inicio + 2]]
        valor, mejor, mini = max(grupo, key=lambda g: g[0])
        conservar = valor > cfg.nitidez_min and (
            anterior is None or cv2.absdiff(anterior, mini).mean() > cfg.diferencia_min
        )
        for _, ruta, _ in grupo:
            if not conservar or ruta != mejor:
                ruta.unlink()
        if conservar:
            elegidas.append({
                "name": mejor.name,
                "seconds": (int(mejor.stem) - 1) / cfg.fps,
                "sharpness": valor,
            })
            anterior = mini
    return elegidas


def huella(video: Path) -> str:
    """SHA-256 del archivo completo."""
    with video.open("rb") as flujo:
        return hashlib.file_digest(flujo, "sha256").hexdigest()


def extraer_fotogramas(video: Path, destino: Path, cfg: ConfigVideo) -> dict:
    """Ejecuta la etapa completa y devuelve el manifiesto de vistas."""
    info = inspeccionar(video)
    if info["duracion"] > cfg.duracion_max_s or info["ancho"] * info["alto"] > 4096 * 2160:
        raise ErrorCaptura(f"Usa un video de hasta {cfg.duracion_max_s:.0f} segundos y resolución máxima 4K.")
    candidatos = decodificar(video, destino, cfg)
    if len(candidatos) > cfg.duracion_max_s * cfg.fps:
        raise ErrorCaptura(f"El video supera los {cfg.duracion_max_s:.0f} segundos.")
    vistas = seleccionar(candidatos, cfg)
    if len(vistas) < cfg.vistas_min:
        raise ErrorCaptura("Faltan vistas nítidas y distintas. Recorre el objeto despacio con buena luz.")
    return {
        "sha256": huella(video),
        "width": info["ancho"],
        "height": info["alto"],
        "duration_seconds": info["duracion"] or len(candidatos) / cfg.fps,
        "frames": vistas,
    }
