"""Escena sintética para probar el estéreo: un plano con textura aleatoria.

Todas las cámaras miran en +z con rotación identidad y se desplazan en x/y,
por lo que la profundidad verdadera es la misma constante en todas las vistas.
"""

from __future__ import annotations

import cv2
import numpy as np

from nube.geometria import Camara

ANCHO, ALTO = 96, 72
PROFUNDIDAD = 2.0
K = np.array([[80.0, 0, (ANCHO - 1) / 2], [0, 80.0, (ALTO - 1) / 2], [0, 0, 1]])


def textura(semilla: int = 0) -> np.ndarray:
    """Ruido suave en [0, 1] que cubre el plano z = PROFUNDIDAD."""
    rng = np.random.default_rng(semilla)
    ruido = rng.random((64, 64)).astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(ruido, (512, 512), interpolation=cv2.INTER_CUBIC), (0, 0), 2)


def camara_en(x: float, y: float) -> Camara:
    """Cámara con centro (x, y, 0) mirando en +z."""
    return Camara(K, np.eye(3), -np.array([x, y, 0.0]), ANCHO, ALTO)


def renderizar(cam: Camara, tex: np.ndarray) -> np.ndarray:
    """Imagen en gris de la cámara: intersecta cada rayo con el plano."""
    u, v = np.meshgrid(np.arange(ANCHO, dtype=np.float32), np.arange(ALTO, dtype=np.float32))
    x = (u - K[0, 2]) / K[0, 0] * PROFUNDIDAD + cam.centro[0]
    y = (v - K[1, 2]) / K[1, 1] * PROFUNDIDAD + cam.centro[1]
    # El plano abarca [-2, 2] en x e y y se mapea a la textura de 512 px.
    mapa_x = ((x + 2) / 4 * 511).astype(np.float32)
    mapa_y = ((y + 2) / 4 * 511).astype(np.float32)
    return cv2.remap(tex, mapa_x, mapa_y, cv2.INTER_LINEAR)
