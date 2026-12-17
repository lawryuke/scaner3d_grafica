"""Pruebas del núcleo C++/CUDA con datos sintéticos.

Cada algoritmo se valida contra la geometría conocida y, si hay GPU, se
comprueba que CPU y CUDA dan el mismo resultado.
"""

import numpy as np
import pytest
from escena_sintetica import ALTO, ANCHO, PROFUNDIDAD, K, camara_en, renderizar, textura

from nube import _nucleo, nucleo
from nube.geometria import homografias

MOTORES = [_nucleo.cpu] + ([_nucleo.cuda] if nucleo.cuda_disponible() else [])
IDS = ["cpu", "cuda"][: len(MOTORES)]


@pytest.fixture(scope="module")
def barrido():
    """Vista de referencia en el origen y cuatro fuentes desplazadas."""
    tex = textura()
    ref = camara_en(0, 0)
    fuentes = [camara_en(0.25, 0), camara_en(-0.25, 0), camara_en(0, 0.25), camara_en(0, -0.25)]
    M, b = homografias(ref, fuentes)
    imagenes = np.stack([renderizar(c, tex) for c in fuentes])
    return renderizar(ref, tex), imagenes, M, b


@pytest.mark.parametrize("motor", MOTORES, ids=IDS)
def test_barrido_recupera_el_plano(motor, barrido):
    ref, fuentes, M, b = barrido
    prof, conf = motor.barrido_planos(ref, fuentes, M, b, 1.0, 4.0, num_planos=96)
    interior = (slice(10, ALTO - 10), slice(10, ANCHO - 10))
    validos = conf[interior] > 0.8
    assert validos.mean() > 0.9
    assert np.median(np.abs(prof[interior][validos] - PROFUNDIDAD)) < 0.02


@pytest.mark.skipif(len(MOTORES) < 2, reason="sin GPU")
def test_barrido_cpu_y_cuda_coinciden(barrido):
    ref, fuentes, M, b = barrido
    p_cpu, c_cpu = _nucleo.cpu.barrido_planos(ref, fuentes, M, b, 1.0, 4.0, num_planos=64)
    p_gpu, c_gpu = _nucleo.cuda.barrido_planos(ref, fuentes, M, b, 1.0, 4.0, num_planos=64)
    # --use_fast_math cambia algunos redondeos; casi todos los píxeles deben coincidir.
    assert np.mean(np.abs(p_cpu - p_gpu) < 1e-3) > 0.98
    assert np.mean(np.abs(c_cpu - c_gpu) < 1e-3) > 0.98


def _camaras(n):
    cams = [camara_en(0.2 * i, 0) for i in range(n)]
    Ks = np.stack([c.K for c in cams]).astype(np.float32)
    Rs = np.stack([c.R for c in cams]).astype(np.float32)
    ts = np.stack([c.t for c in cams]).astype(np.float32)
    return Ks, Rs, ts


@pytest.mark.parametrize("motor", MOTORES, ids=IDS)
def test_consistencia_detecta_un_mapa_erroneo(motor):
    Ks, Rs, ts = _camaras(3)
    profs = np.full((3, ALTO, ANCHO), PROFUNDIDAD, np.float32)
    profs[2] *= 1.1  # la tercera vista está equivocada
    vecinos = np.array([[1, 2], [0, 2], [0, 1]], np.int32)
    mascara = motor.filtro_consistencia(profs, Ks, Rs, ts, vecinos, 1.0, 0.01, 1)
    # Las vistas 0 y 1 se confirman entre sí donde se solapan; la 2 no coincide con nadie.
    assert mascara[0].mean() > 0.6 and mascara[1].mean() > 0.6
    assert mascara[2].sum() == 0
    estricta = motor.filtro_consistencia(profs, Ks, Rs, ts, vecinos, 1.0, 0.01, 2)
    assert estricta.sum() == 0


@pytest.mark.parametrize("motor", MOTORES, ids=IDS)
def test_retroproyectar(motor):
    prof = np.full((ALTO, ANCHO), PROFUNDIDAD, np.float32)
    valido = np.zeros((ALTO, ANCHO), np.uint8)
    valido[5:15, 20:30] = 1
    color = np.random.default_rng(1).integers(0, 255, (ALTO, ANCHO, 3), dtype=np.uint8)
    cam = camara_en(1.0, 0)
    xyz, rgb = motor.retroproyectar(prof, valido, color, K, cam.R, cam.t)
    assert xyz.shape == (100, 3) and rgb.shape == (100, 3)
    assert np.allclose(xyz[:, 2], PROFUNDIDAD)
    # El primer punto es el píxel (u=20, v=5) desplazado por el centro de la cámara.
    esperado_x = (20 - K[0, 2]) / K[0, 0] * PROFUNDIDAD + 1.0
    assert xyz[0, 0] == pytest.approx(esperado_x, abs=1e-5)
    assert np.array_equal(rgb[0], color[5, 20])


@pytest.mark.parametrize("motor", MOTORES, ids=IDS)
def test_submuestreo_voxel(motor):
    rng = np.random.default_rng(2)
    xyz = rng.random((5000, 3), dtype=np.float32)
    rgb = rng.integers(0, 255, (5000, 3), dtype=np.uint8)
    salida, colores = motor.submuestreo_voxel(xyz, rgb, 0.25)
    assert len(salida) == 64  # 4 x 4 x 4 vóxeles en el cubo unitario
    assert colores.shape == (64, 3)
    referencia, _ = _nucleo.cpu.submuestreo_voxel(xyz, rgb, 0.25)
    assert np.allclose(salida, referencia, atol=1e-4)


def test_formas_invalidas():
    with pytest.raises(ValueError):
        _nucleo.cpu.submuestreo_voxel(np.zeros((4, 2), np.float32), np.zeros((4, 3), np.uint8), 0.1)
