"""Geometría de cámaras estenopeicas (pinhole).

Convención (la misma de COLMAP): un punto del mundo X se lleva a la cámara con
``x_cam = R @ X + t`` y al píxel con ``K @ x_cam``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camara:
    """Cámara calibrada y sin distorsión.

    Atributos:
        K: matriz intrínseca 3x3.
        R: rotación mundo→cámara 3x3.
        t: traslación mundo→cámara (3,).
        ancho, alto: tamaño de la imagen en píxeles.
    """

    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    ancho: int
    alto: int

    @property
    def centro(self) -> np.ndarray:
        """Posición de la cámara en el mundo: C = -R^T t."""
        return -self.R.T @ self.t

    @property
    def eje_optico(self) -> np.ndarray:
        """Dirección hacia donde mira la cámara (unitaria, en el mundo)."""
        return self.R[2]

    def escalada(self, factor: float) -> Camara:
        """Cámara equivalente para una imagen redimensionada por ``factor``.

        Con el centro del píxel superior izquierdo en (0, 0), al escalar la
        imagen se cumple: cx' = (cx + 0.5) * f - 0.5.
        """
        K = self.K.astype(np.float64).copy()
        K[0, 0] *= factor
        K[1, 1] *= factor
        K[0, 2] = (K[0, 2] + 0.5) * factor - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * factor - 0.5
        return Camara(K, self.R, self.t, round(self.ancho * factor), round(self.alto * factor))

    def proyectar(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Proyecta puntos (N,3). Devuelve (píxeles (N,2), profundidades (N,))."""
        xc = X @ self.R.T + self.t
        z = xc[:, 2]
        uv = (xc @ self.K.T)[:, :2] / np.where(np.abs(z) < 1e-12, 1e-12, z)[:, None]
        return uv, z


def homografias(ref: Camara, fuentes: list[Camara]) -> tuple[np.ndarray, np.ndarray]:
    """Matrices para el barrido de planos (ver ``Homografia`` en comun.hpp).

    Para un píxel p de la referencia a profundidad d, su posición en la fuente
    es ``d * M @ p + b`` (en coordenadas homogéneas).

    Devuelve M (S,3,3) y b (S,3) en float32.
    """
    K_inv = np.linalg.inv(ref.K)
    Ms, bs = [], []
    for f in fuentes:
        R_rel = f.R @ ref.R.T
        Ms.append(f.K @ R_rel @ K_inv)
        bs.append(f.K @ (f.t - R_rel @ ref.t))
    return np.asarray(Ms, np.float32), np.asarray(bs, np.float32)


def rango_profundidad(cam: Camara, centro: np.ndarray, radio: float) -> tuple[float, float]:
    """Rango de profundidad que cubre una esfera (la caja del objeto).

    Se usa para limitar las hipótesis del barrido de planos al objeto.
    """
    z = float((cam.R @ centro + cam.t)[2])
    margen = radio * np.sqrt(3.0)  # la esfera circunscrita al cubo de lado 2*radio
    cercano = max(z - margen, 0.05 * max(z, 1e-6))
    return cercano, max(z + margen, cercano * 1.01)


def angulo_entre(a: np.ndarray, b: np.ndarray) -> float:
    """Ángulo en grados entre dos vectores."""
    c = np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def elegir_vecinas(
    camaras: list[Camara],
    centro: np.ndarray,
    cantidad: int,
    angulo_min: float = 4.0,
    angulo_max: float = 45.0,
    angulo_ideal: float = 15.0,
) -> list[list[int]]:
    """Elige, para cada vista, las vistas fuente más útiles para el estéreo.

    Se miden los ángulos de triangulación desde el centro del objeto: con
    ángulos muy pequeños la profundidad es imprecisa y con ángulos grandes las
    imágenes se parecen poco. Se prefieren las vistas cercanas a ``angulo_ideal``.
    """
    direcciones = [c.centro - centro for c in camaras]
    vecinas = []
    for i, di in enumerate(direcciones):
        candidatas = []
        for j, dj in enumerate(direcciones):
            ang = angulo_entre(di, dj)
            if j != i and angulo_min <= ang <= angulo_max:
                candidatas.append((abs(ang - angulo_ideal), j))
        vecinas.append([j for _, j in sorted(candidatas)[:cantidad]])
    return vecinas
