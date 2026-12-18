"""Genera la figura del README: foto, nube densa, malla y malla con color.

Cada fila es una vista del video; las cuatro columnas usan exactamente la misma
cámara calibrada, así que la comparación es directa. El dibujo se hace en
NumPy (sin OpenGL): los triángulos se rellenan con puntos de muestreo
baricéntricos y un z-buffer, y se iluminan con la normal de cada cara.

Uso::

    .venv/bin/python scripts/figura_readme.py ejemplo/mi_objeto docs/img/mi_objeto.jpg --vistas 0 20 35
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from nube.calibracion import camaras_del_modelo, cargar_modelo
from nube.exportar import leer_ply
from nube.geometria import Camara
from nube.trabajo import RutasTrabajo, leer_json

FONDO = np.array([41, 35, 16], np.uint8)  # mismo tono oscuro que el visor web (BGR)


def dibujar_muestras(cam: Camara, puntos: np.ndarray, colores: np.ndarray, alto: int, ancho: int,
                     radio: int = 0) -> np.ndarray:
    """Proyecta puntos con color y conserva el más cercano en cada píxel (z-buffer)."""
    uv, z = cam.proyectar(puntos.astype(np.float64))
    orden = np.argsort(-z)  # de lejos a cerca: el último en escribirse gana
    uv, z, colores = np.round(uv[orden]).astype(int), z[orden], colores[orden]
    imagen = np.empty((alto, ancho, 3), np.uint8)
    imagen[:] = FONDO
    for dy in range(-radio, radio + 1):
        for dx in range(-radio, radio + 1):
            x, y = uv[:, 0] + dx, uv[:, 1] + dy
            ok = (z > 0) & (x >= 0) & (x < ancho) & (y >= 0) & (y < alto)
            imagen[y[ok], x[ok]] = colores[ok]
    return imagen


def dibujar_malla(cam: Camara, v: np.ndarray, rgb: np.ndarray, caras: np.ndarray, alto: int, ancho: int,
                  con_color: bool) -> np.ndarray:
    """Rellena los triángulos con muestras baricéntricas; sombreado de Lambert desde la cámara."""
    a, b, c = (v[caras[:, i]].astype(np.float64) for i in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    luz = 0.25 + 0.75 * np.abs(normal @ -cam.eje_optico)

    paso = np.linspace(0, 1, 9)
    w1, w2 = np.meshgrid(paso, paso)
    dentro = w1 + w2 <= 1
    w1, w2 = w1[dentro], w2[dentro]
    w0 = 1 - w1 - w2
    muestras = (a[:, None] * w0[None, :, None] + b[:, None] * w1[None, :, None]
                + c[:, None] * w2[None, :, None]).reshape(-1, 3)
    if con_color:
        ca, cb, cc = (rgb[caras[:, i]].astype(np.float64) for i in range(3))
        base = (ca[:, None] * w0[None, :, None] + cb[:, None] * w1[None, :, None]
                + cc[:, None] * w2[None, :, None])
        tono = base * (0.55 + 0.45 * luz)[:, None, None]
    else:
        tono = np.repeat((235 * luz)[:, None, None], len(w0), axis=1).repeat(3, axis=2)
    colores = np.clip(tono.reshape(-1, 3), 0, 255).astype(np.uint8)[:, ::-1]  # RGB -> BGR
    return dibujar_muestras(cam, muestras, colores, alto, ancho)


def recorte_cuadrado(mascara: np.ndarray, margen: float = 1.15) -> tuple[slice, slice]:
    """Cuadrado centrado en lo dibujado (sin los fragmentos más alejados)."""
    ys, xs = np.nonzero(mascara)
    y0, y1 = np.percentile(ys, [3, 97])
    x0, x1 = np.percentile(xs, [3, 97])
    lado = int(max(y1 - y0, x1 - x0) * margen)
    lado = min(lado, *mascara.shape)
    cy, cx = int((y0 + y1) / 2), int((x0 + x1) / 2)
    y = int(np.clip(cy - lado // 2, 0, mascara.shape[0] - lado))
    x = int(np.clip(cx - lado // 2, 0, mascara.shape[1] - lado))
    return slice(y, y + lado), slice(x, x + lado)


def rotulo(imagen: np.ndarray, texto: str) -> np.ndarray:
    imagen = imagen.copy()
    escala = max(0.5, imagen.shape[1] / 600)
    cv2.putText(imagen, texto, (12, int(34 * escala)), cv2.FONT_HERSHEY_SIMPLEX, escala, (255, 255, 255),
                max(1, int(2 * escala)), cv2.LINE_AA)
    return imagen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trabajo", type=Path)
    parser.add_argument("salida", type=Path)
    parser.add_argument("--vistas", type=int, nargs="+", default=[0, 20, 35])
    parser.add_argument("--panel", type=int, default=320, help="lado de cada panel en píxeles")
    args = parser.parse_args()

    rutas = RutasTrabajo(args.trabajo)
    intento = rutas.intento(int(leer_json(rutas.estado, {}).get("attempt", 1)))
    nombres, camaras = camaras_del_modelo(cargar_modelo(rutas))
    xyz, rgb_nube, _ = leer_ply(intento / "nube.ply")
    v, rgb_malla, caras = leer_ply(intento / "malla.ply")

    filas = []
    for i in args.vistas:
        cam, foto = camaras[i], cv2.imread(str(rutas.imagenes / nombres[i]))
        alto, ancho = foto.shape[:2]
        nube = dibujar_muestras(cam, xyz, rgb_nube[:, ::-1], alto, ancho, radio=1)
        gris = dibujar_malla(cam, v, rgb_malla, caras, alto, ancho, con_color=False)
        color = dibujar_malla(cam, v, rgb_malla, caras, alto, ancho, con_color=True)
        sy, sx = recorte_cuadrado(np.any(gris != FONDO, axis=2))
        titulos = ["Foto", "Nube densa", "Malla", "Malla con color"]
        paneles = [cv2.resize(p[sy, sx], (args.panel, args.panel), interpolation=cv2.INTER_AREA)
                   for p in (foto, nube, gris, color)]
        filas.append(np.hstack([rotulo(p, t) for p, t in zip(paneles, titulos)]))
    figura = np.vstack(filas)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.salida), figura, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{args.salida}: {figura.shape[1]}x{figura.shape[0]}")


if __name__ == "__main__":
    main()
