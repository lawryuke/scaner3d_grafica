"""Pruebas de la fusión TSDF y la extracción Surface Nets.

Se usa una esfera porque su forma exacta es conocida: la malla debe ser cerrada,
tener las normales hacia fuera y encerrar el volumen correcto.
"""

import numpy as np
import pytest

from nube import _nucleo, nucleo
from nube.geometria import Camara
from nube.mallado import limpiar_componentes, normales_vertices

MOTORES = [_nucleo.cpu] + ([_nucleo.cuda] if nucleo.cuda_disponible() else [])
IDS = ["cpu", "cuda"][: len(MOTORES)]
RADIO = 0.6
N = 48
ORIGEN = np.full(3, -1.0, np.float32)
TAM = 2.0 / (N - 1)


def tsdf_esfera(truncamiento=0.1):
    """TSDF analítica de una esfera centrada en el origen."""
    eje = ORIGEN[0] + TAM * np.arange(N)
    z, y, x = np.meshgrid(eje, eje, eje, indexing="ij")  # índice [z, y, x]
    sdf = np.sqrt(x**2 + y**2 + z**2) - RADIO
    tsdf = np.clip(sdf / truncamiento, -1, 1).astype(np.float32)
    peso = np.ones_like(tsdf)
    color = np.zeros(tsdf.shape + (3,), np.uint8)
    color[..., 0] = 200
    return tsdf, peso, color


def volumen_con_signo(v, f):
    """Volumen encerrado (positivo si las normales apuntan hacia fuera)."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def es_cerrada(f):
    """En una malla cerrada y orientada, cada arista dirigida aparece una sola vez
    y su opuesta también existe."""
    aristas = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    unicas = {tuple(a) for a in aristas}
    return len(unicas) == len(aristas) and all((b, a) in unicas for a, b in unicas)


@pytest.mark.parametrize("motor", MOTORES, ids=IDS)
def test_esfera_analitica(motor):
    v, c, f = motor.extraer_superficie(*tsdf_esfera(), ORIGEN, TAM)
    distancias = np.linalg.norm(v, axis=1)
    assert np.abs(distancias - RADIO).max() < 0.5 * TAM
    assert es_cerrada(f)
    volumen = volumen_con_signo(v, f)
    assert volumen == pytest.approx(4 / 3 * np.pi * RADIO**3, rel=0.03)  # positivo: normales hacia fuera
    assert np.all(c[:, 0] == 200)


@pytest.mark.skipif(len(MOTORES) < 2, reason="sin GPU")
def test_cpu_y_cuda_coinciden():
    datos = tsdf_esfera()
    v1, c1, f1 = _nucleo.cpu.extraer_superficie(*datos, ORIGEN, TAM)
    v2, c2, f2 = _nucleo.cuda.extraer_superficie(*datos, ORIGEN, TAM)
    assert np.array_equal(f1, f2) and np.array_equal(c1, c2)
    assert np.allclose(v1, v2, atol=1e-5)


def test_sin_observar_no_hay_superficie():
    tsdf, peso, color = tsdf_esfera()
    peso[:] = 0
    v, _, f = _nucleo.cpu.extraer_superficie(tsdf, peso, color, ORIGEN, TAM, peso_min=1)
    assert len(v) == 0 and len(f) == 0


def camaras_alrededor(cantidad=12, distancia=3.0, ancho=80, alto=80, focal=70.0):
    """Cámaras en un anillo (y algo elevadas) que miran al origen."""
    K = np.array([[focal, 0, (ancho - 1) / 2], [0, focal, (alto - 1) / 2], [0, 0, 1]])
    camaras = []
    for i in range(cantidad):
        ang = 2 * np.pi * i / cantidad
        centro = distancia * np.array([np.cos(ang), 0.5 * (-1) ** i, np.sin(ang)])
        adelante = -centro / np.linalg.norm(centro)
        derecha = np.cross(adelante, [0, 1.0, 0])
        derecha /= np.linalg.norm(derecha)
        abajo = np.cross(adelante, derecha)
        R = np.stack([derecha, abajo, adelante])
        camaras.append(Camara(K, R, -R @ centro, ancho, alto))
    return camaras


def profundidad_esfera(cam):
    """Mapa de profundidad (z de cámara) de la esfera, por intersección rayo-esfera."""
    u, v = np.meshgrid(np.arange(cam.ancho), np.arange(cam.alto))
    rayos_cam = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0], (v - cam.K[1, 2]) / cam.K[1, 1], np.ones_like(u, float)], -1)
    d = rayos_cam @ cam.R  # dirección en el mundo (sin normalizar, z_cam = 1)
    o = cam.centro
    a, b, c = (d * d).sum(-1), 2 * (d @ o), o @ o - RADIO**2
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
    return np.where(disc > 0, t, 0).astype(np.float32)  # t es la profundidad z porque z_cam(d) = 1


@pytest.mark.parametrize("motor", MOTORES, ids=IDS)
def test_fusion_desde_mapas(motor):
    camaras = camaras_alrededor()
    profs = np.stack([profundidad_esfera(c) for c in camaras])
    colores = np.full(profs.shape + (3,), 90, np.uint8)
    K = np.stack([c.K for c in camaras]).astype(np.float32)
    R = np.stack([c.R for c in camaras]).astype(np.float32)
    t = np.stack([c.t for c in camaras]).astype(np.float32)
    tsdf, peso, color = motor.integrar_tsdf(profs, colores, K, R, t, ORIGEN, TAM, N, 3 * TAM)
    assert peso.max() > 0
    v, c, f = motor.extraer_superficie(tsdf, peso, color, ORIGEN, TAM, 1.0)
    assert len(f) > 1000
    # El tamaño de píxel limita la precisión; los vértices quedan cerca de la esfera.
    assert np.median(np.abs(np.linalg.norm(v, axis=1) - RADIO)) < TAM
    assert volumen_con_signo(v, f) > 0
    assert np.abs(c.astype(int) - 90).max() <= 1


def test_limpiar_componentes_y_normales():
    v, c, f = _nucleo.cpu.extraer_superficie(*tsdf_esfera(), ORIGEN, TAM)
    # Se añade un triángulo suelto, que debe desaparecer.
    v2 = np.concatenate([v, [[5, 5, 5], [5, 6, 5], [6, 5, 5]]]).astype(np.float32)
    c2 = np.concatenate([c, np.zeros((3, 3), np.uint8)])
    f2 = np.concatenate([f, [[len(v), len(v) + 1, len(v) + 2]]])
    v3, c3, f3 = limpiar_componentes(v2, c2, f2, fraccion_min=0.05)
    assert len(v3) == len(v) and len(f3) == len(f) and len(c3) == len(v)
    normales = normales_vertices(v3, f3)
    # En una esfera centrada la normal es paralela a la posición y apunta hacia fuera.
    assert np.mean(np.einsum("ij,ij->i", normales, v3 / np.linalg.norm(v3, axis=1, keepdims=True))) > 0.98


def test_estereo_completo_esfera_texturizada():
    """Del estéreo a la malla con las mismas funciones que usa el pipeline."""
    from dataclasses import replace

    from nube.config import ConfigDensa, ConfigMalla
    from nube.densificacion import Vista, filtrar_mapas, mapas_profundidad, nube_desde_mapas
    from nube.mallado import malla_desde_mapas

    camaras = camaras_alrededor(cantidad=24, distancia=2.0, ancho=128, alto=128, focal=150.0)
    vistas = []
    for cam in camaras:
        prof = profundidad_esfera(cam)
        u, v = np.meshgrid(np.arange(cam.ancho), np.arange(cam.alto))
        rayos = np.stack([(u - cam.K[0, 2]) / cam.K[0, 0], (v - cam.K[1, 2]) / cam.K[1, 1], np.ones(u.shape)], -1)
        X = cam.centro + (rayos @ cam.R) * prof[..., None]
        # Textura 3D fija sobre la superficie (no depende de la cámara).
        gris = 0.5 + 0.25 * np.sin(17 * X[..., 0]) * np.sin(13 * X[..., 1]) + 0.25 * np.sin(23 * X[..., 2] + 5 * X[..., 0])
        gris = np.where(prof > 0, gris, 0.0).astype(np.float32)
        color = np.repeat((gris * 255).astype(np.uint8)[..., None], 3, axis=2)
        vistas.append(Vista("v", cam, gris, color, prof > 0))

    motor = nucleo.motor()
    cfg = replace(ConfigDensa(), num_planos=96, divisiones_voxel=64)
    centro = np.zeros(3)
    crudos = mapas_profundidad(vistas, centro, 1.0, cfg, motor)
    profs = filtrar_mapas(vistas, crudos, centro, motor, vecinos=cfg.vecinos_consistencia, umbral_px=cfg.umbral_px,
                          umbral_rel=cfg.umbral_rel, consistentes_min=cfg.consistentes_min)
    xyz, _ = nube_desde_mapas(vistas, profs, centro, 1.0, cfg, motor)
    assert len(xyz) > 500
    assert np.median(np.abs(np.linalg.norm(xyz, axis=1) - RADIO)) < 0.02

    cm = ConfigMalla(resolucion=64)
    profs = filtrar_mapas(vistas, crudos, centro, motor, vecinos=cfg.vecinos_consistencia, umbral_px=cm.umbral_px,
                          umbral_rel=cm.umbral_rel, consistentes_min=cm.consistentes_min)
    malla = malla_desde_mapas(vistas, profs, centro, 1.0, cm, motor)
    # Voxel de 2/63 ≈ 0.032: se exige una malla casi completa con error menor que medio vóxel.
    assert len(malla.caras) > 10000
    assert np.median(np.abs(np.linalg.norm(malla.vertices, axis=1) - RADIO)) < 0.016
