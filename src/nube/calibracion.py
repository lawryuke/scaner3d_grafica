"""Etapa 2: calibrar las cámaras con COLMAP (estructura a partir del movimiento).

COLMAP detecta puntos SIFT en cada vista, los empareja entre vistas y estima a
la vez la pose de cada cámara y una nube de puntos *dispersa*. Después
rectifica las imágenes (elimina la distorsión de la lente) para que el estéreo
denso pueda usar el modelo estenopeico simple.
"""

from __future__ import annotations

import numpy as np
import pycolmap

from nube.eventos import ErrorCaptura
from nube.geometria import Camara
from nube.trabajo import RutasTrabajo

_HILOS = 2


def _vistas_registradas(modelo: pycolmap.Reconstruction) -> set[str]:
    return {im.name for im in modelo.images.values() if im.has_pose}


def _cubre_el_recorrido(registradas: set[str], nombres: list[str]) -> bool:
    """Exige vistas registradas en cada cuarto del video, no solo en un tramo."""
    tramos = np.array_split(nombres, 4)
    return len(registradas) >= max(8, 0.65 * len(nombres)) and all(
        registradas.intersection(t) for t in tramos
    )


def calibrar(rutas: RutasTrabajo, nombres: list[str]) -> dict:
    """Estima las poses y rectifica las imágenes. Devuelve un resumen."""
    rutas.colmap.mkdir(exist_ok=True)
    base = str(rutas.colmap / "features.db")
    imagenes = str(rutas.fotogramas)
    dispersa = rutas.colmap / "sparse"
    dispersa.mkdir(exist_ok=True)

    pycolmap.extract_features(
        base, imagenes,
        camera_mode=pycolmap.CameraMode.SINGLE,  # un solo teléfono => una cámara
        device=pycolmap.Device.cpu,
        extraction_options={"num_threads": _HILOS, "max_image_size": 1280},
    )
    emparejado = {"matching_options": {"num_threads": _HILOS}, "device": pycolmap.Device.cpu}
    pycolmap.match_sequential(base, **emparejado)  # vistas consecutivas del video

    opciones = pycolmap.IncrementalPipelineOptions()
    opciones.num_threads = _HILOS
    opciones.min_model_size = 6
    for metodo in ("sequential", "exhaustive"):
        if metodo == "exhaustive":
            # Si el emparejado secuencial no cerró la vuelta, se prueba con todos los pares.
            pycolmap.match_exhaustive(base, **emparejado)
        modelos = pycolmap.incremental_mapping(base, imagenes, str(dispersa), options=opciones)
        if not modelos:
            continue
        modelo = max(modelos.values(), key=lambda m: m.num_reg_images())
        registradas = _vistas_registradas(modelo)
        if _cubre_el_recorrido(registradas, nombres):
            break
    else:
        raise ErrorCaptura("Las cámaras no cubren el recorrido. Repite la toma con más solapamiento.")

    elegido = rutas.colmap / "registrado"
    elegido.mkdir(exist_ok=True)
    modelo.write(str(elegido))
    rutas.rectificado.mkdir(exist_ok=True)
    pycolmap.undistort_images(
        str(rutas.rectificado), str(elegido), imagenes,
        undistort_options={"max_image_size": 1280},
    )
    return {
        "registered": len(registradas),
        "selected": len(nombres),
        "matching": metodo,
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
