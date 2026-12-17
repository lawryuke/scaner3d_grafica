"""Etapa 4: nube de puntos densa (estéreo multivista + fusión).

Para cada vista:
  1. Se eligen vistas fuente con buen ángulo de triangulación.
  2. El núcleo (CUDA o C++) estima un mapa de profundidad por barrido de planos
     dentro del rango que cubre la caja del objeto.
  3. Se descartan píxeles con baja confianza o fuera de la máscara.
Luego, para todas las vistas a la vez:
  4. ``filtrar_mapas``: se conservan solo los píxeles confirmados por otras
     vistas (consistencia). La malla usa los mismos mapas con umbrales más amplios.
  5. ``nube_desde_mapas``: se retroproyectan a 3D, se recortan a la caja, se
     reducen por vóxel y se eliminan los puntos aislados.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from nube import nucleo
from nube.config import ConfigDensa
from nube.geometria import Camara, elegir_vecinas, homografias, rango_profundidad
from nube.mascaras import leer_mascara

# Recibe (vistas hechas, total, mapas calculados hasta ahora) para mostrar el avance.
Progreso = Callable[[int, int, np.ndarray], None]


@dataclass
class Vista:
    """Datos de una vista ya escalada a la resolución del estéreo."""

    nombre: str
    camara: Camara
    gris: np.ndarray      # float32 (H, W) en [0, 1]
    color: np.ndarray     # uint8 (H, W, 3) RGB
    mascara: np.ndarray   # bool (H, W)


def cargar_vistas(nombres: list[str], camaras: list[Camara], imagenes: Path,
                  mascaras: Path, lado_max: int) -> list[Vista]:
    """Lee imágenes y máscaras y las reduce a ``lado_max`` píxeles."""
    vistas = []
    for nombre, cam in zip(nombres, camaras):
        bgr = cv2.imread(str(imagenes / nombre))
        if bgr is None:
            raise ValueError(f"No se pudo leer la vista {nombre}.")
        factor = min(1.0, lado_max / max(bgr.shape[:2]))
        cam_escalada = cam.escalada(factor) if factor < 1.0 else cam
        tam = (cam_escalada.ancho, cam_escalada.alto)
        if tam != (bgr.shape[1], bgr.shape[0]):
            bgr = cv2.resize(bgr, tam, interpolation=cv2.INTER_AREA)
        vistas.append(Vista(
            nombre=nombre,
            camara=cam_escalada,
            gris=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0,
            color=np.ascontiguousarray(bgr[..., ::-1]),
            mascara=leer_mascara(mascaras / nombre, (tam[1], tam[0])),
        ))
    if len({v.gris.shape for v in vistas}) != 1:
        raise ValueError("Todas las vistas deben tener el mismo tamaño.")
    return vistas


def _matrices(camaras: list[Camara]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.stack([c.K for c in camaras]).astype(np.float32)
    R = np.stack([c.R for c in camaras]).astype(np.float32)
    t = np.stack([c.t for c in camaras]).astype(np.float32)
    return K, R, t


def mapas_profundidad(vistas: list[Vista], centro: np.ndarray, radio: float,
                      cfg: ConfigDensa, motor, progreso: Progreso | None = None) -> np.ndarray:
    """Calcula un mapa de profundidad por vista. Devuelve (V, H, W); 0 = sin dato."""
    camaras = [v.camara for v in vistas]
    fuentes_por_vista = elegir_vecinas(camaras, centro, min(cfg.num_fuentes, nucleo.MAX_FUENTES))
    profs = np.zeros((len(vistas),) + vistas[0].gris.shape, np.float32)
    for i, (vista, fuentes) in enumerate(zip(vistas, fuentes_por_vista)):
        if fuentes:
            M, b = homografias(vista.camara, [camaras[j] for j in fuentes])
            cercano, lejano = rango_profundidad(vista.camara, centro, radio)
            prof, conf = motor.barrido_planos(
                vista.gris, np.stack([vistas[j].gris for j in fuentes]), M, b,
                cercano, lejano, num_planos=cfg.num_planos, radio_ventana=cfg.radio_ventana,
                paso_ventana=cfg.paso_ventana, mejores_k=cfg.mejores_k,
            )
            prof[(conf < cfg.confianza_min) | ~vista.mascara] = 0.0
            profs[i] = prof
        if progreso:
            progreso(i + 1, len(vistas), profs)
    return profs


def filtrar_mapas(vistas: list[Vista], profs: np.ndarray, centro: np.ndarray, motor, *,
                  vecinos: int, umbral_px: float, umbral_rel: float, consistentes_min: int) -> np.ndarray:
    """Deja en 0 los píxeles que otras vistas no confirman (consistencia geométrica).

    Un píxel se conserva si al menos ``consistentes_min`` de sus ``vecinos`` vistas
    ven el mismo punto con un error menor que ``umbral_px`` píxeles y
    ``umbral_rel`` de diferencia relativa de profundidad. La nube usa umbrales
    estrictos; la malla, más permisivos (la TSDF promedia el ruido y necesita
    mapas más completos).
    """
    camaras = [v.camara for v in vistas]
    K, R, t = _matrices(camaras)
    vecinas = elegir_vecinas(camaras, centro, vecinos, angulo_min=2.0, angulo_max=60.0)
    tabla = np.full((len(vistas), vecinos), -1, np.int32)
    for i, v in enumerate(vecinas):
        tabla[i, :len(v)] = v
    validos = motor.filtro_consistencia(profs, K, R, t, tabla, umbral_px, umbral_rel, consistentes_min)
    return np.where(validos > 0, profs, 0.0).astype(np.float32)


def nube_desde_mapas(vistas: list[Vista], profs: np.ndarray, centro: np.ndarray, radio: float,
                     cfg: ConfigDensa, motor) -> tuple[np.ndarray, np.ndarray]:
    """Convierte los mapas filtrados en una sola nube limpia dentro de la caja."""
    K, R, t = _matrices([v.camara for v in vistas])
    partes_xyz, partes_rgb = [], []
    for i, vista in enumerate(vistas):
        valido = (profs[i] > 0).astype(np.uint8)
        xyz, rgb = motor.retroproyectar(profs[i], valido, vista.color, K[i], R[i], t[i])
        partes_xyz.append(xyz)
        partes_rgb.append(rgb)
    xyz = np.concatenate(partes_xyz) if partes_xyz else np.zeros((0, 3), np.float32)
    rgb = np.concatenate(partes_rgb) if partes_rgb else np.zeros((0, 3), np.uint8)

    dentro = np.all(np.abs(xyz - centro) <= radio, axis=1)
    xyz, rgb = xyz[dentro], rgb[dentro]
    if len(xyz):
        xyz, rgb = motor.submuestreo_voxel(xyz, rgb, 2.0 * radio / cfg.divisiones_voxel)
    return quitar_atipicos(xyz, rgb, cfg.vecinos_atipicos, cfg.desviaciones_atipicos)


def quitar_atipicos(xyz: np.ndarray, rgb: np.ndarray, k: int, desviaciones: float):
    """Elimina puntos cuya distancia media a sus k vecinos es anómala."""
    if len(xyz) <= k:
        return xyz, rgb
    distancias, _ = cKDTree(xyz).query(xyz, k=k + 1)
    media = distancias[:, 1:].mean(axis=1)
    conservar = media < media.mean() + desviaciones * media.std()
    return xyz[conservar], rgb[conservar]
