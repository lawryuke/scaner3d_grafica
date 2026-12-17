"""Etapa 2: calibrar las cámaras con COLMAP (estructura a partir del movimiento).

COLMAP detecta puntos SIFT en cada vista, los empareja entre vistas y estima a
la vez la pose de cada cámara y una nube de puntos *dispersa*. Después
rectifica las imágenes (elimina la distorsión de la lente) para que el estéreo
denso pueda usar el modelo estenopeico simple.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pycolmap

from nube.eventos import ErrorCaptura
from nube.geometria import Camara
from nube.trabajo import RutasTrabajo

_HILOS = 2


def _vistas_registradas(modelo: pycolmap.Reconstruction) -> set[str]:
    return {im.name for im in modelo.images.values() if im.has_pose}


def cubre_el_recorrido(registradas: set[str], nombres: list[str]) -> bool:
    """Indica si hay vistas registradas en cada cuarto del video, no solo en un tramo."""
    tramos = np.array_split(nombres, 4)
    return len(registradas) >= max(8, 0.65 * len(nombres)) and all(
        registradas.intersection(t) for t in tramos
    )


def calibrar(rutas: RutasTrabajo, nombres: list[str], avisar: Callable[[str], None] = lambda _: None) -> dict:
    """Estima las poses y rectifica las imágenes. Devuelve un resumen.

    No exige que se registre todo el recorrido: si COLMAP no cierra la vuelta se
    usa el modelo con más vistas y se reconstruye la parte que cubre
    (``"complete": false`` en el resumen). Solo falla si no hay modelo útil.
    """
    rutas.colmap.mkdir(exist_ok=True)
    base = str(rutas.colmap / "features.db")
    imagenes = str(rutas.fotogramas)
    dispersa = rutas.colmap / "sparse"
    dispersa.mkdir(exist_ok=True)

    avisar(f"Detectando puntos SIFT en {len(nombres)} vistas")
    pycolmap.extract_features(
        base, imagenes,
        camera_mode=pycolmap.CameraMode.SINGLE,  # un solo teléfono => una cámara
        device=pycolmap.Device.cpu,
        extraction_options={"num_threads": _HILOS, "max_image_size": 1280},
    )
    emparejado = {"matching_options": {"num_threads": _HILOS}, "device": pycolmap.Device.cpu}
    avisar("Emparejando vistas consecutivas")
    pycolmap.match_sequential(base, **emparejado)  # vistas consecutivas del video

    opciones = pycolmap.IncrementalPipelineOptions()
    opciones.num_threads = _HILOS
    opciones.min_model_size = 3
    # Umbrales algo más permisivos que los de COLMAP: superficies con poca
    # textura (una mesa lisa) dan pocos puntos por vista.
    opciones.min_num_matches = 10
    opciones.mapper.abs_pose_min_num_inliers = 15
    opciones.mapper.abs_pose_min_inlier_ratio = 0.15
    opciones.mapper.init_min_num_inliers = 50
    opciones.mapper.max_reg_trials = 5
    modelo, metodo = None, ""
    for intento in ("sequential", "exhaustive"):
        if intento == "exhaustive":
            # Si el emparejado secuencial no cerró la vuelta, se prueba con todos los pares.
            avisar("La vuelta no cerró: emparejando todos los pares de vistas")
            pycolmap.match_exhaustive(base, **emparejado)
        avisar("Estimando la pose de cada cámara")
        carpeta = dispersa / intento
        carpeta.mkdir(exist_ok=True)
        modelos = pycolmap.incremental_mapping(base, imagenes, str(carpeta), options=opciones)
        if modelos:
            mayor = max(modelos.values(), key=lambda m: m.num_reg_images())
            if modelo is None or mayor.num_reg_images() > modelo.num_reg_images():
                modelo, metodo = mayor, intento
        if modelo is not None and cubre_el_recorrido(_vistas_registradas(modelo), nombres):
            break
    if modelo is None or modelo.num_reg_images() < 3:
        raise ErrorCaptura("COLMAP no pudo ubicar las cámaras. Graba con más luz y textura alrededor del objeto.")
    registradas = _vistas_registradas(modelo)

    elegido = rutas.colmap / "registrado"
    elegido.mkdir(exist_ok=True)
    modelo.write(str(elegido))
    avisar(f"{len(registradas)} de {len(nombres)} cámaras ubicadas; rectificando imágenes")
    rutas.rectificado.mkdir(exist_ok=True)
    pycolmap.undistort_images(
        str(rutas.rectificado), str(elegido), imagenes,
        undistort_options={"max_image_size": 1280},
    )
    return {
        "registered": len(registradas),
        "selected": len(nombres),
        "matching": metodo,
        "complete": cubre_el_recorrido(registradas, nombres),
        "reprojection_px": modelo.compute_mean_reprojection_error(),
    }


def cargar_modelo(rutas: RutasTrabajo) -> pycolmap.Reconstruction:
    """Modelo rectificado (cámaras sin distorsión) producido por ``calibrar``."""
    return pycolmap.Reconstruction(str(rutas.rectificado / "sparse"))


def camaras_del_modelo(modelo: pycolmap.Reconstruction) -> tuple[list[str], list[Camara]]:
    """Convierte las vistas de COLMAP a ``Camara``, ordenadas por nombre.

    COLMAP sitúa el centro del píxel superior izquierdo en (0.5, 0.5); el núcleo
    lo sitúa en (0, 0), así que se resta 0.5 al punto principal.
    """
    vistas = sorted(modelo.images.values(), key=lambda im: im.name)
    nombres, camaras = [], []
    for im in vistas:
        cam = modelo.cameras[im.camera_id]
        K = cam.calibration_matrix().astype(np.float64)
        K[0, 2] -= 0.5
        K[1, 2] -= 0.5
        pose = im.cam_from_world()
        camaras.append(Camara(K, pose.rotation.matrix(), np.asarray(pose.translation), cam.width, cam.height))
        nombres.append(im.name)
    return nombres, camaras


def puntos_dispersos(modelo: pycolmap.Reconstruction, min_vistas: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Nube dispersa de COLMAP: puntos vistos en al menos ``min_vistas`` imágenes."""
    xyz, rgb = [], []
    for p in modelo.points3D.values():
        if p.track.length() >= min_vistas:
            xyz.append(p.xyz)
            rgb.append(p.color)
    return np.asarray(xyz, np.float32).reshape(-1, 3), np.asarray(rgb, np.uint8).reshape(-1, 3)
