"""Etapa 5: malla triangular a partir de los mapas de profundidad filtrados.

1. **Fusión TSDF** (núcleo C++/CUDA): la caja del objeto se divide en n^3
   vóxeles; cada vóxel guarda el promedio de su distancia con signo a la
   superficie vista desde todas las cámaras (positiva delante, negativa detrás).
2. **Surface Nets** (núcleo C++/CUDA): se coloca un vértice en cada celda donde
   la distancia cambia de signo y se unen con cuadriláteros. Es la variante
   *dual* de Marching Cubes: no necesita tablas de casos y da mallas cerradas.
3. **Limpieza** (Python): se eliminan los fragmentos pequeños sueltos y se
   calculan normales por vértice para que el visor ilumine bien la malla.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from nube.config import ConfigMalla
from nube.densificacion import Vista


@dataclass
class Malla:
    """Malla triangular con color por vértice."""

    vertices: np.ndarray  # float32 (N, 3)
    colores: np.ndarray   # uint8 (N, 3)
    caras: np.ndarray     # int32 (M, 3)
    normales: np.ndarray  # float32 (N, 3)


def malla_desde_mapas(vistas: list[Vista], profs: np.ndarray, centro: np.ndarray, radio: float,
                      cfg: ConfigMalla, motor, avisar: Callable[[str], None] = lambda _: None) -> Malla:
    """Fusiona los mapas de profundidad ``profs`` (V, H, W; 0 = sin dato) en una malla."""
    n = cfg.resolucion
    tam = 2.0 * radio / (n - 1)
    origen = (np.asarray(centro) - radio).astype(np.float32)
    K = np.stack([v.camara.K for v in vistas]).astype(np.float32)
    R = np.stack([v.camara.R for v in vistas]).astype(np.float32)
    t = np.stack([v.camara.t for v in vistas]).astype(np.float32)
    colores = np.stack([v.color for v in vistas])

    avisar(f"Fusión TSDF en {n}³ vóxeles")
    tsdf, peso, color = motor.integrar_tsdf(profs, colores, K, R, t, origen, tam, n,
                                            cfg.truncamiento_voxeles * tam)
    avisar("Extrayendo la superficie (Surface Nets)")
    vertices, rgb, caras = motor.extraer_superficie(tsdf, peso, color, origen, tam, cfg.peso_min)
    avisar(f"Quitando piezas sueltas de {len(caras):,} triángulos".replace(",", " "))
    vertices, rgb, caras = limpiar_componentes(vertices, rgb, caras, cfg.fraccion_componente_min)
    return Malla(vertices, rgb, caras, normales_vertices(vertices, caras))


def limpiar_componentes(vertices: np.ndarray, colores: np.ndarray, caras: np.ndarray,
                        fraccion_min: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Elimina las piezas conectadas con menos de ``fraccion_min`` de las caras totales.

    Dos vértices están conectados si comparten un triángulo; las piezas se hallan
    con componentes conexas de ese grafo.
    """
    if len(caras) == 0:
        return vertices, colores, caras
    n = len(vertices)
    filas = np.concatenate([caras[:, 0], caras[:, 1], caras[:, 2]])
    columnas = np.concatenate([caras[:, 1], caras[:, 2], caras[:, 0]])
    grafo = coo_matrix((np.ones(len(filas), np.int8), (filas, columnas)), shape=(n, n))
    _, etiqueta = connected_components(grafo, directed=False)
    caras_por_pieza = np.bincount(etiqueta[caras[:, 0]], minlength=etiqueta.max() + 1)
    piezas_validas = caras_por_pieza >= fraccion_min * len(caras)

    caras = caras[piezas_validas[etiqueta[caras[:, 0]]]]
    usados = np.zeros(n, bool)
    usados[caras.ravel()] = True
    nuevo_indice = np.cumsum(usados) - 1  # renumeración compacta de los vértices
    return vertices[usados], colores[usados], nuevo_indice[caras].astype(np.int32)


def normales_vertices(vertices: np.ndarray, caras: np.ndarray) -> np.ndarray:
    """Normal por vértice: suma de las normales de sus triángulos (ponderadas por área)."""
    normales = np.zeros(vertices.shape, np.float64)
    if len(caras):
        a, b, c = (vertices[caras[:, i]].astype(np.float64) for i in range(3))
        por_cara = np.cross(b - a, c - a)  # su longitud es el doble del área
        for i in range(3):
            np.add.at(normales, caras[:, i], por_cara)
    largo = np.linalg.norm(normales, axis=1, keepdims=True)
    return (normales / np.maximum(largo, 1e-12)).astype(np.float32)
