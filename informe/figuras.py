"""Genera las figuras y las cifras del informe a partir de un trabajo ya procesado.

Repite la fase densa (mapas de profundidad, filtros, nube y malla) midiendo cada
paso, con CUDA y, si se pide, también con la versión C++ en CPU. Las figuras se
guardan en ``informe/figuras`` y las cifras en ``informe/datos.json``.

Uso::

    .venv/bin/python informe/figuras.py ejemplo/torito --cpu
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))

import figura_readme as fr  # renderizador por software del README

from nube import _nucleo, caja
from nube.calibracion import camaras_del_modelo, cargar_modelo, puntos_dispersos
from nube.config import Config
from nube.densificacion import cargar_vistas, filtrar_mapas, mapas_profundidad, nube_desde_mapas
from nube.exportar import leer_ply, orientacion_vertical
from nube.geometria import elegir_vecinas, homografias, rango_profundidad
from nube.mallado import malla_desde_mapas
from nube.mascaras import leer_mascara
from nube.trabajo import RutasTrabajo, leer_json

FIGURAS = Path(__file__).resolve().parent / "figuras"
VISTAS = [0, 12, 24, 36]  # vistas de ejemplo repartidas por el recorrido


def guardar(nombre: str, imagen: np.ndarray) -> None:
    cv2.imwrite(str(FIGURAS / nombre), imagen, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"figuras/{nombre}: {imagen.shape[1]}x{imagen.shape[0]}")


def alto_fijo(imagen: np.ndarray, alto: int) -> np.ndarray:
    return cv2.resize(imagen, (round(imagen.shape[1] * alto / imagen.shape[0]), alto), interpolation=cv2.INTER_AREA)


def colorear(mapa: np.ndarray, minimo: float, maximo: float) -> np.ndarray:
    """Mapa escalar a color (turbo); los píxeles sin dato (0) quedan negros."""
    norm = np.clip((mapa - minimo) / (maximo - minimo), 0, 1)
    imagen = cv2.applyColorMap((255 * norm).astype(np.uint8), cv2.COLORMAP_TURBO)
    imagen[mapa <= 0] = 0
    return imagen


def cronometrar(funcion, *args, **kwargs):
    inicio = time.perf_counter()
    resultado = funcion(*args, **kwargs)
    return resultado, time.perf_counter() - inicio


def fase_densa(vistas, centro, radio, cfg: Config, motor) -> dict:
    """La fase densa del pipeline, paso a paso, con el tiempo de cada uno."""
    d, m = cfg.densa, cfg.malla
    t = {}
    crudos, t["mapas"] = cronometrar(mapas_profundidad, vistas, centro, radio, d, motor)
    estrictos, t["filtro_nube"] = cronometrar(
        filtrar_mapas, vistas, crudos, centro, motor, vecinos=d.vecinos_consistencia,
        umbral_px=d.umbral_px, umbral_rel=d.umbral_rel, consistentes_min=d.consistentes_min)
    (xyz, rgb), t["nube"] = cronometrar(nube_desde_mapas, vistas, estrictos, centro, radio, d, motor)
    amplios, t["filtro_malla"] = cronometrar(
        filtrar_mapas, vistas, crudos, centro, motor, vecinos=d.vecinos_consistencia,
        umbral_px=m.umbral_px, umbral_rel=m.umbral_rel, consistentes_min=m.consistentes_min)
    malla, t["malla"] = cronometrar(malla_desde_mapas, vistas, amplios, centro, radio, m, motor)
    return {"crudos": crudos, "estrictos": estrictos, "amplios": amplios, "xyz": xyz, "rgb": rgb,
            "malla": malla, "tiempos": {k: round(v, 2) for k, v in t.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trabajo", type=Path)
    parser.add_argument("--cpu", action="store_true", help="medir también la versión CPU (tarda varios minutos)")
    args = parser.parse_args()
    FIGURAS.mkdir(exist_ok=True)

    rutas = RutasTrabajo(args.trabajo)
    cfg = Config.perfil("normal")
    modelo = cargar_modelo(rutas)
    nombres, camaras = camaras_del_modelo(modelo)
    centro, radio = caja.obtener(rutas, modelo)
    T = orientacion_vertical([c.R for c in camaras], centro)
    fotos = [cv2.imread(str(rutas.imagenes / n)) for n in nombres]
    datos: dict = {"vistas": len(nombres), "imagen": list(fotos[0].shape[1::-1]),
                   "calibracion": leer_json(rutas.calibracion), "radio_caja": radio}
    cam0 = modelo.cameras[next(iter(modelo.cameras))]
    datos["focal_px"] = [round(float(v), 1) for v in cam0.params[:2]]

    # --- Entrada ---------------------------------------------------------------
    guardar("entrada.jpg", np.hstack([alto_fijo(fotos[i], 520) for i in VISTAS]))

    # --- Máscaras y caja --------------------------------------------------------
    esquinas = centro + radio * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    aristas = [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b).bit_count() == 1]
    paneles, fraccion_mascara = [], []
    for i in range(len(nombres)):
        mascara = leer_mascara(rutas.mascaras / nombres[i], fotos[i].shape[:2])
        fraccion_mascara.append(float(mascara.mean()))
        if i not in VISTAS[:3]:
            continue
        panel = fotos[i].copy()
        panel[mascara] = (0.55 * panel[mascara] + 0.45 * np.array([60, 200, 60])).astype(np.uint8)
        contornos, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contornos, -1, (0, 230, 255), 3)
        uv, _ = camaras[i].proyectar(esquinas)
        for a, b in aristas:
            cv2.line(panel, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)),
                     (255, 220, 0), 2, cv2.LINE_AA)
        paneles.append(alto_fijo(panel, 520))
    guardar("mascaras.jpg", np.hstack(paneles))
    datos["mascara_media"] = round(100 * float(np.mean(fraccion_mascara)), 1)

    # --- Nube dispersa: sobre una cámara y vista superior con la trayectoria -------
    xyz_d, rgb_d = puntos_dispersos(modelo)
    dentro = np.all(np.abs(xyz_d - centro) <= radio, axis=1)
    datos["dispersa"] = {"puntos": len(xyz_d), "en_caja": int(dentro.sum())}
    i = VISTAS[1]
    izquierda = (0.35 * fotos[i]).astype(np.uint8)
    uv, z = camaras[i].proyectar(xyz_d)
    for (u, v), zz, color, en in zip(np.round(uv).astype(int), z, rgb_d[:, ::-1], dentro):
        if zz > 0 and 0 <= u < izquierda.shape[1] and 0 <= v < izquierda.shape[0]:
            cv2.circle(izquierda, (u, v), 4, tuple(int(c) for c in color) if en else (150, 150, 150), -1)
    lado = 900
    arriba = np.full((lado, lado, 3), fr.FONDO, np.uint8)
    rot = T[:3, :3]
    p = (xyz_d - centro) @ rot.T
    cams = np.array([(c.centro - centro) @ rot.T for c in camaras])
    escala = 0.45 * lado / np.abs(cams[:, [0, 2]]).max()

    def a_pixel(q):
        return int(lado / 2 + escala * q[0]), int(lado / 2 - escala * q[2])

    for q, color, en in zip(p, rgb_d[:, ::-1], dentro):
        cv2.circle(arriba, a_pixel(q), 2, tuple(int(c) for c in color) if en else (110, 110, 110), -1)
    for k in range(len(cams)):
        cv2.line(arriba, a_pixel(cams[k]), a_pixel(cams[(k + 1) % len(cams)]) if k + 1 < len(cams) else a_pixel(cams[k]),
                 (255, 160, 60), 2, cv2.LINE_AA)
        cv2.circle(arriba, a_pixel(cams[k]), 6, (255, 160, 60), -1)
        eje = camaras[k].eje_optico @ rot.T
        cv2.line(arriba, a_pixel(cams[k]), a_pixel(cams[k] + 0.25 * radio * eje), (255, 220, 160), 2, cv2.LINE_AA)
    guardar("nube_dispersa.jpg", np.hstack([alto_fijo(izquierda, 640), alto_fijo(arriba, 640)]))

    # --- Fase densa (CUDA) -------------------------------------------------------
    vistas = cargar_vistas(nombres, camaras, rutas.imagenes, rutas.mascaras, cfg.densa.lado_max)
    alto, ancho = vistas[0].gris.shape
    datos["mapa"] = [ancho, alto]
    gpu = fase_densa(vistas, centro, radio, cfg, _nucleo.cuda)
    datos["tiempos_cuda"] = gpu["tiempos"]
    en_mascara = sum(int(v.mascara.sum()) for v in vistas)
    datos["pixeles"] = {
        "mascara": en_mascara,
        "crudos": int((gpu["crudos"] > 0).sum()),
        "estrictos": int((gpu["estrictos"] > 0).sum()),
        "amplios": int((gpu["amplios"] > 0).sum()),
    }
    malla = gpu["malla"]
    datos["nube"] = len(gpu["xyz"])
    datos["malla"] = {"vertices": len(malla.vertices), "triangulos": len(malla.caras)}
    datos["voxel_nube"] = 2 * radio / cfg.densa.divisiones_voxel
    datos["voxel_malla"] = 2 * radio / (cfg.malla.resolucion - 1)

    # Comprobación: la fase densa repetida da el mismo resultado que el ejemplo publicado.
    intento = rutas.intento(int(leer_json(rutas.estado, {}).get("attempt", 1)))
    _, _, caras_pub = leer_ply(intento / "malla.ply")
    datos["coincide_con_ejemplo"] = bool(len(caras_pub) == len(malla.caras))

    # Distancia de la nube (filtro estricto) a la malla: medida de coherencia interna.
    muestras = malla.vertices[malla.caras].mean(axis=1)  # centros de los triángulos
    dist, _ = cKDTree(np.vstack([malla.vertices, muestras])).query(gpu["xyz"])
    datos["nube_a_malla"] = {
        "mediana_voxeles": round(float(np.median(dist) / datos["voxel_malla"]), 2),
        "p90_voxeles": round(float(np.percentile(dist, 90) / datos["voxel_malla"]), 2),
    }

    # --- Profundidad de una vista ---------------------------------------------------
    i = VISTAS[1]
    fuentes = elegir_vecinas([v.camara for v in vistas], centro, cfg.densa.num_fuentes)[i]
    M, b = homografias(vistas[i].camara, [vistas[j].camara for j in fuentes])
    cerca, lejos = rango_profundidad(vistas[i].camara, centro, radio)
    prof, conf = _nucleo.cuda.barrido_planos(vistas[i].gris, np.stack([vistas[j].gris for j in fuentes]), M, b,
                                             cerca, lejos, num_planos=cfg.densa.num_planos)
    validos = gpu["crudos"][i][gpu["crudos"][i] > 0]
    lo, hi = np.percentile(validos, [2, 98])
    conf_img = cv2.applyColorMap((255 * np.clip(conf, 0, 1)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    paneles = [vistas[i].color[..., ::-1], colorear(prof, lo, hi), conf_img,
               colorear(gpu["crudos"][i], lo, hi), colorear(gpu["estrictos"][i], lo, hi),
               colorear(gpu["amplios"][i], lo, hi)]
    titulos = ["Foto", "Profundidad", "Confianza ZNCC", "Mascara + conf.", "Filtro nube", "Filtro malla"]
    sy, sx = fr.recorte_cuadrado(vistas[i].mascara, margen=1.3)
    paneles = [fr.rotulo(cv2.resize(np.ascontiguousarray(p[sy, sx]), (340, 340)), t) for p, t in zip(paneles, titulos)]
    guardar("profundidad.jpg", np.vstack([np.hstack(paneles[:3]), np.hstack(paneles[3:])]))
    datos["rango_profundidad"] = [round(float(cerca), 3), round(float(lejos), 3)]
    datos["fuentes_ejemplo"] = len(fuentes)

    # --- Corte horizontal de la TSDF ---------------------------------------------
    n = cfg.malla.resolucion
    tam = 2.0 * radio / (n - 1)
    origen = (centro - radio).astype(np.float32)
    K = np.stack([v.camara.K for v in vistas]).astype(np.float32)
    R = np.stack([v.camara.R for v in vistas]).astype(np.float32)
    tt = np.stack([v.camara.t for v in vistas]).astype(np.float32)
    tsdf, peso, _ = _nucleo.cuda.integrar_tsdf(gpu["amplios"], np.stack([v.color for v in vistas]), K, R, tt,
                                              origen, tam, n, cfg.malla.truncamiento_voxeles * tam)
    # Corte horizontal: la vertical no coincide con un eje del volumen, así que se
    # muestrea un plano oblicuo (interpolación trilineal) a la altura del cuerpo.
    alturas = (malla.vertices - centro) @ T[1, :3]
    h = float(np.percentile(alturas, 65))
    planta = (malla.vertices - centro) @ T[[0, 2], :3].T
    medio = np.median(planta, axis=0)
    semilado = 1.6 * float(np.percentile(np.abs(planta - medio), 90))
    lado_px = 320
    a, c = np.meshgrid(np.linspace(-semilado, semilado, lado_px), np.linspace(semilado, -semilado, lado_px))
    puntos = centro + (medio[0] + a)[..., None] * T[0, :3] + h * T[1, :3] + (medio[1] + c)[..., None] * T[2, :3]
    idx = ((puntos - origen) / tam)[..., ::-1].reshape(-1, 3).T  # orden de índices [z, y, x]
    corte = map_coordinates(tsdf, idx, order=1, cval=1.0).reshape(lado_px, lado_px)
    peso_corte = map_coordinates(peso, idx, order=0, cval=0.0).reshape(lado_px, lado_px)
    rojo = np.array([60, 60, 220], float)
    azul = np.array([220, 120, 40], float)
    blanco = np.array([245, 245, 245], float)
    c3 = corte[..., None]
    imagen = np.where(c3 > 0, blanco * (1 - c3) + azul * c3, blanco * (1 + c3) - rojo * c3).astype(np.uint8)
    observado = peso_corte >= cfg.malla.peso_min
    imagen[~observado] = (70, 70, 70)
    imagen = cv2.resize(imagen, (640, 640), interpolation=cv2.INTER_NEAREST)
    dentro = cv2.resize(((corte < 0) & observado).astype(np.uint8), (640, 640), interpolation=cv2.INTER_NEAREST)
    imagen[cv2.morphologyEx(dentro, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = (0, 0, 0)
    guardar("tsdf.jpg", imagen)
    datos["tsdf"] = {"n": n, "observados": round(100 * float((peso >= cfg.malla.peso_min).mean()), 1),
                     "memoria_mib": round((tsdf.nbytes + peso.nbytes + n**3 * 3) / 2**20)}

    # --- Resultado desde las cámaras ---------------------------------------------
    fr_args = [sys.executable, str(RAIZ / "scripts/figura_readme.py"), str(args.trabajo)]
    subprocess.run(fr_args + [str(FIGURAS / "vista0.jpg"), "--vistas", "12", "--panel", "420"], check=True)
    subprocess.run(fr_args + [str(FIGURAS / "vistas.jpg"), "--vistas", "0", "24", "36", "--panel", "320"],
                   check=True)

    # --- Efecto de la resolución de la TSDF -------------------------------------
    resoluciones = []
    for n_res in (128, 192, 256, 320):
        m_n, seg = cronometrar(malla_desde_mapas, vistas, gpu["amplios"], centro, radio,
                               replace(cfg.malla, resolucion=n_res), _nucleo.cuda)
        resoluciones.append({"n": n_res, "vertices": len(m_n.vertices), "triangulos": len(m_n.caras),
                             "segundos": round(seg, 2)})
    datos["resoluciones"] = resoluciones

    # --- Visor OpenGL ---------------------------------------------------------------
    visor = RAIZ / "visor/visor"
    capturas = []
    for archivo, extra in (("malla.ply", ["--modo", "f"]), ("malla.ply", ["--modo", "w", "--zoom", "1.4"]),
                           ("nube.ply", [])):
        salida = FIGURAS.parent / f"captura_{len(capturas)}.ppm"
        subprocess.run([str(visor), str(intento / archivo), *extra, "--captura", str(salida)], check=True,
                       stdout=subprocess.DEVNULL, timeout=60)
        imagen = cv2.imread(str(salida))
        salida.unlink()
        h, w = imagen.shape[:2]
        capturas.append(alto_fijo(imagen[:, (w - h) // 2:(w + h) // 2], 480))
    guardar("visor.jpg", np.hstack(capturas))

    # --- CPU -----------------------------------------------------------------------
    if args.cpu:
        cpu = fase_densa(vistas, centro, radio, cfg, _nucleo.cpu)
        datos["tiempos_cpu"] = cpu["tiempos"]
        datos["cpu_igual_cuda"] = {
            "nube": len(cpu["xyz"]),
            "triangulos": len(cpu["malla"].caras),
            "mapas_dif_max": float(np.abs(cpu["crudos"] - gpu["crudos"]).max()),
            "pixeles_distintos": int(((cpu["crudos"] > 0) != (gpu["crudos"] > 0)).sum()),
        }

    salida = FIGURAS.parent / "datos.json"
    salida.write_text(json.dumps(datos, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(datos, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
