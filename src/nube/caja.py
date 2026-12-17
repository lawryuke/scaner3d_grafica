"""Caja de reconstrucción: el cubo (centro, radio) que contiene al objeto.

Limita el rango de profundidades del estéreo y recorta la nube final. Se estima
con los puntos dispersos de COLMAP que caen dentro de las máscaras; el usuario
puede ajustarla en la pantalla de revisión.
"""

from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np
import pycolmap

from nube.calibracion import camaras_del_modelo, cargar_modelo
from nube.mascaras import leer_mascara
from nube.trabajo import RutasTrabajo, guardar_json, leer_json

# Esquinas del cubo unitario. El índice i tiene un bit por eje (x=4, y=2, z=1),
# así el cliente une i con i^1, i^2 e i^4 para dibujar las aristas.
ESQUINAS = np.array(list(product((-1, 1), repeat=3)), np.float64)


def _validar(centro: np.ndarray, radio: float) -> None:
    if radio < 1e-8 or not np.isfinite(radio) or not np.isfinite(centro).all():
        raise ValueError("La caja estimada es degenerada.")


def estimar(modelo: pycolmap.Reconstruction, rutas: RutasTrabajo) -> tuple[np.ndarray, float]:
    """Caja automática a partir de los puntos dispersos que caen en las máscaras."""
    votos: Counter[int] = Counter()
    rayos = []
    for im in sorted(modelo.images.values(), key=lambda im: im.name):
        cam = modelo.cameras[im.camera_id]
        mascara = leer_mascara(rutas.mascaras / im.name, (cam.height, cam.width))
        if not 0.003 < mascara.mean() < 0.98:
            raise ValueError(f"Corrige la máscara de {im.name} antes de continuar.")
        # Rayo desde la cámara hacia el centro de la silueta (para el caso sin puntos).
        yy, xx = np.nonzero(mascara)
        direccion = np.linalg.solve(cam.calibration_matrix(), [np.median(xx), np.median(yy), 1.0])
        mundo_desde_cam = im.cam_from_world().inverse()
        direccion = mundo_desde_cam.rotation.matrix() @ direccion
        rayos.append((np.asarray(mundo_desde_cam.translation), direccion / np.linalg.norm(direccion)))
        for p in im.points2D:
            if p.has_point3D():
                x, y = p.xy.astype(int)
                if 0 <= x < cam.width and 0 <= y < cam.height and mascara[y, x]:
                    votos[p.point3D_id] += 1

    xyz = np.array([modelo.points3D[k].xyz for k, v in votos.items() if v >= 3])
    if len(xyz) >= 12:
        bajo, alto = np.percentile(xyz, [1, 99], axis=0)
        centro = (bajo + alto) / 2
        radio = float(max(alto - bajo) * 0.65)
    else:
        # Punto más cercano (mínimos cuadrados) a todos los rayos de las siluetas.
        proyectores = [np.eye(3) - np.outer(d, d) for _, d in rayos]
        A = np.sum(proyectores, axis=0)
        b = np.sum([P @ o for P, (o, _) in zip(proyectores, rayos)], axis=0)
        centro = np.linalg.lstsq(A, b, rcond=None)[0]
        radio = float(np.median([np.linalg.norm(o - centro) for o, _ in rayos]) * 0.25)
    _validar(centro, radio)
    return centro, radio


def obtener(rutas: RutasTrabajo, modelo: pycolmap.Reconstruction | None = None) -> tuple[np.ndarray, float]:
    """Caja fijada por el usuario si existe; si no, la estimada."""
    manual = leer_json(rutas.caja)
    if manual:
        centro, radio = np.asarray(manual["center"], np.float64), float(manual["radius"])
        _validar(centro, radio)
        return centro, radio
    return estimar(modelo or cargar_modelo(rutas), rutas)


def caja_revision(rutas: RutasTrabajo) -> dict:
    """Caja con las proyecciones de sus 8 esquinas en cada vista (para el cliente).

    Las proyecciones usan la convención del lienzo del navegador (centro del
    píxel en +0.5). Una esquina detrás de la cámara se envía como ``None``.
    """
    modelo = cargar_modelo(rutas)
    centro, radio = obtener(rutas, modelo)
    esquinas = centro + radio * ESQUINAS
    proyecciones = {}
    for nombre, cam in zip(*camaras_del_modelo(modelo)):
        uv, z = cam.proyectar(esquinas)
        proyecciones[nombre] = [(p + 0.5).tolist() if zi > 0 else None for p, zi in zip(uv, z)]
    datos = {"center": centro.tolist(), "radius": radio, "projections": proyecciones}
    guardar_json(rutas.caja_vista, datos)
    return datos
