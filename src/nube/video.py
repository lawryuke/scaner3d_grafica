"""Etapa 1: extraer del video las vistas nítidas y distintas.

1. ``ffprobe`` valida el archivo (pista de video) y lee su duración.
2. ``ffmpeg`` decodifica a ``fps`` fotogramas por segundo (menos en videos
   largos, para no pasar de ``candidatos_max``) y los reduce a ``lado_max``
   píxeles. Aplica la rotación que guarda el teléfono en el archivo.
3. Si el video cambia de vertical a horizontal a mitad de la toma, todos los
   fotogramas se llevan a la orientación mayoritaria y al mismo tamaño
   (COLMAP usa una sola cámara).
4. De cada par de fotogramas se conserva el más nítido (varianza del
   laplaciano) y se descartan los que casi no cambian respecto al anterior.

No hay límite de duración, tamaño ni resolución.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from collections.abc import Callable
from dataclasses import replace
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


def frecuencia(duracion: float, cfg: ConfigVideo) -> float:
    """Fotogramas por segundo a decodificar: ``fps`` o menos si el video es largo."""
    if duracion <= 0:
        return cfg.fps
    return min(cfg.fps, cfg.candidatos_max / duracion)


def decodificar(video: Path, destino: Path, cfg: ConfigVideo, fps: float) -> list[Path]:
    """Guarda los fotogramas como PNG numerados (000001.png, ...)."""
    destino.mkdir(parents=True, exist_ok=True)
    maximo = cfg.candidatos_max + 1  # tope por si la duración declarada es falsa
    filtro = f"fps={fps:.6f},scale={cfg.lado_max}:{cfg.lado_max}:force_original_aspect_ratio=decrease"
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


def uniformar_orientacion(rutas: list[Path]) -> None:
    """Deja todos los fotogramas con la orientación y el tamaño mayoritarios.

    Girar 90° una imagen equivale a girar la cámara sobre su eje, algo que la
    calibración admite; lo que no admite es mezclar tamaños con una sola cámara.
    """
    # Ancho y alto se leen de la cabecera PNG (bytes 16-24) sin decodificar la imagen.
    tamanos = {}
    for ruta in rutas:
        with ruta.open("rb") as flujo:
            tamanos[ruta] = struct.unpack(">II", flujo.read(24)[16:])
    if len(set(tamanos.values())) <= 1:
        return
    verticales = sum(alto > ancho for ancho, alto in tamanos.values())
    vertical = verticales * 2 > len(rutas)
    # Tamaño de referencia: el más frecuente entre los que ya tienen esa orientación.
    validos = [t for t in tamanos.values() if (t[1] > t[0]) == vertical]
    ancho_ref, alto_ref = max(set(validos), key=validos.count)
    for ruta in rutas:
        imagen = cv2.imread(str(ruta), cv2.IMREAD_COLOR)
        if (imagen.shape[0] > imagen.shape[1]) != vertical:
            imagen = cv2.rotate(imagen, cv2.ROTATE_90_CLOCKWISE)
        if imagen.shape[:2] != (alto_ref, ancho_ref):
            imagen = cv2.resize(imagen, (ancho_ref, alto_ref), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(ruta), imagen)


def miniatura(ruta: Path) -> np.ndarray:
    """Versión pequeña en gris, suficiente para medir nitidez y cambios."""
    gris = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if gris is None:
        raise ErrorCaptura("No se pudo decodificar una vista del video.")
    return cv2.resize(gris, (160, 120), interpolation=cv2.INTER_AREA)


def nitidez(imagen: np.ndarray) -> float:
    """Varianza del laplaciano: valores altos indican bordes definidos."""
    return float(cv2.Laplacian(imagen, cv2.CV_32F).var())


def seleccionar(candidatos: list[Path], cfg: ConfigVideo, fps: float) -> list[dict]:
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
                "seconds": (int(mejor.stem) - 1) / fps,
                "sharpness": valor,
            })
            anterior = mini
    return elegidas


def huella(video: Path) -> str:
    """SHA-256 del archivo completo."""
    with video.open("rb") as flujo:
        return hashlib.file_digest(flujo, "sha256").hexdigest()


def extraer_fotogramas(video: Path, destino: Path, cfg: ConfigVideo, factor: float = 1.0,
                       avisar: Callable[[str], None] = lambda _: None) -> dict:
    """Ejecuta la etapa completa y devuelve el manifiesto de vistas.

    ``factor`` multiplica la frecuencia de muestreo (más vistas, más solapamiento),
    siempre sin pasar de ``candidatos_max`` fotogramas.
    """
    info = inspeccionar(video)
    fps = frecuencia(info["duracion"], replace(cfg, fps=cfg.fps * factor))
    avisar(f"Decodificando {info['duracion']:.0f} s de video a {fps:.1f} fotogramas por segundo")
    candidatos = decodificar(video, destino, cfg, fps)
    if not candidatos:
        raise ErrorCaptura("No se pudo decodificar ningún fotograma del video.")
    uniformar_orientacion(candidatos)
    avisar(f"Eligiendo las vistas nítidas entre {len(candidatos)} fotogramas")
    vistas = seleccionar(candidatos, cfg, fps)
    if len(vistas) < cfg.vistas_min:
        raise ErrorCaptura("Faltan vistas nítidas y distintas. Recorre el objeto despacio con buena luz.")
    return {
        "sha256": huella(video),
        "width": info["ancho"],
        "height": info["alto"],
        "fps": fps,
        "duration_seconds": info["duracion"] or len(candidatos) / fps,
        "frames": vistas,
    }
