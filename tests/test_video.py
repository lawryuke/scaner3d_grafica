"""Pruebas de la extracción de fotogramas sin límites de duración ni orientación."""

from dataclasses import replace

import cv2
import numpy as np

from nube.config import ConfigVideo
from nube.video import frecuencia, uniformar_orientacion


def test_frecuencia_baja_en_videos_largos():
    cfg = ConfigVideo()
    assert frecuencia(30, cfg) == cfg.fps
    assert frecuencia(0, cfg) == cfg.fps  # duración desconocida
    largo = frecuencia(1200, cfg)  # 20 minutos
    assert largo < cfg.fps and largo * 1200 == cfg.candidatos_max
    assert frecuencia(100, replace(cfg, candidatos_max=100)) == 1.0


def test_uniformar_orientacion_mezcla_vertical_y_horizontal(tmp_path):
    rutas = []
    for i, (alto, ancho) in enumerate([(64, 36)] * 3 + [(36, 64)] * 2 + [(72, 40)]):
        ruta = tmp_path / f"{i + 1:06d}.png"
        cv2.imwrite(str(ruta), np.full((alto, ancho, 3), 100, np.uint8))
        rutas.append(ruta)
    uniformar_orientacion(rutas)
    assert {cv2.imread(str(r)).shape for r in rutas} == {(64, 36, 3)}
