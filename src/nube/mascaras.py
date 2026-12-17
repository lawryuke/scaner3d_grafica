"""Etapa 3: separar el objeto del fondo en cada vista (máscaras).

Se usa GrabCut con un rectángulo inicial centrado (el objeto suele estar en el
centro del encuadre). Si GrabCut deja una vista casi vacía, la máscara de la
vista anterior se traslada con flujo óptico y se usa como semilla.
El usuario puede corregir las máscaras en el cliente web antes de continuar.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from nube.eventos import ErrorCaptura

_REDUCCION = 3            # GrabCut trabaja a 1/3 de resolución (más rápido)
_VACIA = 0.025            # fracción de primer plano bajo la cual se usa la vista previa
_NUCLEO = np.ones((5, 5), np.uint8)


def _grabcut_rectangulo(imagen: np.ndarray) -> np.ndarray:
    """Etiquetas GrabCut usando un rectángulo con margen de 1/12 del borde."""
    alto, ancho = imagen.shape[:2]
    etiquetas = np.zeros((alto, ancho), np.uint8)
    mx, my = ancho // 12, alto // 12
    cv2.grabCut(imagen, etiquetas, (mx, my, ancho - 2 * mx, alto - 2 * my), None, None, 3,
                cv2.GC_INIT_WITH_RECT)
    return etiquetas


def _grabcut_propagado(imagen: np.ndarray, gris: np.ndarray, gris_prev: np.ndarray,
                       mascara_prev: np.ndarray) -> np.ndarray | None:
    """GrabCut sembrado con la máscara anterior desplazada por flujo óptico."""
    flujo = cv2.calcOpticalFlowFarneback(gris, gris_prev, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    y, x = np.indices(gris.shape, dtype=np.float32)
    previa = cv2.remap(mascara_prev, x + flujo[..., 0], y + flujo[..., 1], cv2.INTER_NEAREST)
    semillas = np.full(gris.shape, cv2.GC_PR_BGD, np.uint8)
    semillas[previa > 0] = cv2.GC_PR_FGD
    semillas[cv2.erode(previa, _NUCLEO) > 0] = cv2.GC_FGD
    semillas[[0, -1], :] = cv2.GC_BGD
    semillas[:, [0, -1]] = cv2.GC_BGD
    if not np.any(semillas == cv2.GC_FGD):
        return None
    cv2.grabCut(imagen, semillas, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
    return semillas


def generar_mascaras(imagenes: Path, destino: Path, nombres: list[str],
                     progreso: Callable[[int, int], None] | None = None) -> list[str]:
    """Crea una máscara PNG (0 = fondo, 255 = objeto) por cada vista."""
    destino.mkdir(exist_ok=True)
    gris_prev = mascara_prev = None
    for i, nombre in enumerate(nombres):
        imagen = cv2.imread(str(imagenes / nombre))
        if imagen is None:
            raise ErrorCaptura("No se pudo decodificar una vista rectificada.")
        alto, ancho = imagen.shape[:2]
        pequena = cv2.resize(imagen, (max(16, ancho // _REDUCCION), max(16, alto // _REDUCCION)))
        gris = cv2.cvtColor(pequena, cv2.COLOR_BGR2GRAY)

        etiquetas = _grabcut_rectangulo(pequena)
        if mascara_prev is not None and gris_prev.shape == gris.shape and (etiquetas % 2).mean() < _VACIA:
            propagadas = _grabcut_propagado(pequena, gris, gris_prev, mascara_prev)
            if propagadas is not None:
                etiquetas = propagadas

        # En GrabCut las etiquetas impares (1 y 3) son primer plano.
        gris_prev, mascara_prev = gris, (etiquetas % 2).astype(np.uint8)
        mascara = cv2.resize(mascara_prev * 255, (ancho, alto), interpolation=cv2.INTER_NEAREST)
        if not cv2.imwrite(str(destino / nombre), mascara):
            raise OSError("No se pudo guardar una máscara.")
        if progreso:
            progreso(i + 1, len(nombres))
    return nombres


def leer_mascara(ruta: Path, forma: tuple[int, int]) -> np.ndarray:
    """Máscara booleana con la forma (alto, ancho) indicada."""
    mascara = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    if mascara is None:
        raise ValueError(f"No existe la máscara {ruta.name}.")
    if mascara.shape != forma:
        mascara = cv2.resize(mascara, forma[::-1], interpolation=cv2.INTER_NEAREST)
    return mascara > 127
