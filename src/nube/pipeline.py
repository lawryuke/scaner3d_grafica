"""Pipeline completo: video → vistas → cámaras → máscaras → nube de puntos → malla.

Se ejecuta en dos fases, porque entre ambas el usuario revisa las máscaras:

* ``preparar``: extrae fotogramas, calibra con COLMAP y genera máscaras.
* ``nube`` (o ``ligero``, a menor resolución): calcula la nube densa y la malla
  y publica ``nube.ply``, ``nube.glb``, ``nube.xyz``, ``malla.ply``, ``malla.glb``
  y ``malla.obj``.

Uso::

    python -m nube.pipeline <carpeta-del-trabajo> preparar
    python -m nube.pipeline <carpeta-del-trabajo> nube

El servidor lanza este módulo como proceso aparte y lee sus eventos ``NUBE {...}``.
"""

from __future__ import annotations

import argparse
import resource
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from nube import caja, nucleo
from nube.calibracion import calibrar, camaras_del_modelo, cargar_modelo, puntos_dispersos
from nube.config import Config
from nube.densificacion import cargar_vistas, filtrar_mapas, mapas_profundidad, nube_desde_mapas
from nube.eventos import ErrorCaptura, emitir
from nube.exportar import guardar_glb, guardar_obj, guardar_ply, guardar_xyz, orientacion_vertical
from nube.mallado import malla_desde_mapas
from nube.mascaras import generar_mascaras
from nube.trabajo import RutasTrabajo, guardar_json, leer_json
from nube.video import extraer_fotogramas

MODOS = ("preparar", "nube", "ligero")
VISTAS_PREVIAS = 5  # nubes parciales que se publican mientras se calculan los mapas


def _avisos(etapa: str):
    """Función que publica ``detail`` (el sub-paso en curso) dentro de ``etapa``."""
    return lambda detalle: emitir(etapa, detail=detalle)


def _publicar_dispersa(rutas: RutasTrabajo) -> None:
    """Vista previa tras calibrar: la nube dispersa de COLMAP, sin recortar a la caja.

    Se descartan los puntos muy lejanos (fondo) para que el visor encuadre la escena.
    """
    modelo = cargar_modelo(rutas)
    xyz, rgb = puntos_dispersos(modelo)
    if len(xyz) < 10:
        return
    centro = np.median(xyz, axis=0)
    distancia = np.linalg.norm(xyz - centro, axis=1)
    cerca = distancia <= 1.5 * np.percentile(distancia, 90)
    _, camaras = camaras_del_modelo(modelo)
    salida = rutas.intento(int(leer_json(rutas.estado, {}).get("attempt", 1)))
    salida.mkdir(parents=True, exist_ok=True)
    guardar_glb(salida / "dispersa.glb", xyz[cerca], rgb[cerca], orientacion_vertical([c.R for c in camaras], centro))
    emitir("calibrating", preview="dispersa.glb", detail=f"Nube dispersa: {int(cerca.sum())} puntos")


def preparar(rutas: RutasTrabajo, config: Config) -> None:
    """Fase 1. Cada paso se omite si su resultado ya existe (permite reanudar)."""
    if not rutas.manifiesto.exists():
        emitir("extracting")
        shutil.rmtree(rutas.fotogramas, ignore_errors=True)
        manifiesto = extraer_fotogramas(rutas.video, rutas.fotogramas, config.video, avisar=_avisos("extracting"))
        estado = leer_json(rutas.estado, {})
        if estado.get("digest") and estado["digest"] != manifiesto["sha256"]:
            raise ErrorCaptura("La subida no coincide con el archivo original. Vuelve a importar el video.")
        guardar_json(rutas.manifiesto, manifiesto)
        emitir("extracting", detail=f"{len(manifiesto['frames'])} vistas elegidas")

    if not rutas.calibracion.exists():
        emitir("calibrating")
        shutil.rmtree(rutas.colmap, ignore_errors=True)
        nombres = [f["name"] for f in leer_json(rutas.manifiesto)["frames"]]
        resumen = calibrar(rutas, nombres, _avisos("calibrating"))
        if not resumen["complete"]:
            resumen = _calibrar_con_mas_vistas(rutas, config, resumen)
        guardar_json(rutas.calibracion, resumen)
    _publicar_dispersa(rutas)

    emitir("segmenting", progress=0)
    if not rutas.vistas.exists():
        nombres, _ = camaras_del_modelo(cargar_modelo(rutas))

        def progreso(hechas: int, total: int) -> None:
            emitir("segmenting", progress=int(100 * hechas / total), detail=f"Silueta {hechas} de {total}")

        guardar_json(rutas.vistas, generar_mascaras(rutas.imagenes, rutas.mascaras, nombres, progreso))
    try:
        caja.caja_revision(rutas)
    except ValueError:
        pass  # una máscara vacía se puede corregir en la revisión
    emitir("review")


def _calibrar_con_mas_vistas(rutas: RutasTrabajo, config: Config, resumen: dict) -> dict:
    """Repite extracción y calibración con más fotogramas por segundo.

    Se hace en una carpeta aparte y solo se adopta si registra más vistas; si no,
    se queda el modelo parcial que ya había.
    """
    manifiesto = leer_json(rutas.manifiesto)
    prueba = RutasTrabajo(rutas.raiz / "reintento")
    shutil.rmtree(prueba.raiz, ignore_errors=True)
    prueba.raiz.mkdir()
    try:
        factor = config.video.factor_reintento * manifiesto.get("fps", config.video.fps) / config.video.fps
        emitir("calibrating", detail="Extrayendo más vistas del video")
        nuevo = extraer_fotogramas(rutas.video, prueba.fotogramas, config.video, factor)
        if len(nuevo["frames"]) <= len(manifiesto["frames"]):
            return resumen  # el video no da más vistas distintas
        emitir("calibrating", detail=f"{resumen['registered']} de {resumen['selected']} vistas; se prueba con más")
        try:
            otro = calibrar(prueba, [f["name"] for f in nuevo["frames"]], _avisos("calibrating"))
        except ErrorCaptura:
            return resumen
        if otro["registered"] <= resumen["registered"]:
            return resumen
        for viejo, actual in ((rutas.fotogramas, prueba.fotogramas), (rutas.colmap, prueba.colmap)):
            shutil.rmtree(viejo, ignore_errors=True)
            actual.rename(viejo)
        nuevo["sha256"] = manifiesto["sha256"]
        guardar_json(rutas.manifiesto, nuevo)
        return otro
    finally:
        shutil.rmtree(prueba.raiz, ignore_errors=True)


def reconstruir(rutas: RutasTrabajo, config: Config, intento: int) -> None:
    """Fase 2: nube densa y malla a partir de las vistas, máscaras y caja revisadas."""
    salida = rutas.intento(intento)
    salida.mkdir(parents=True, exist_ok=True)
    modelo = cargar_modelo(rutas)
    nombres, camaras = camaras_del_modelo(modelo)
    centro, radio = caja.obtener(rutas, modelo)
    orientacion = orientacion_vertical([c.R for c in camaras], centro)

    # Vista previa inmediata: los puntos dispersos de COLMAP dentro de la caja.
    dispositivo = "cuda" if nucleo.cuda_disponible() else "cpu"
    emitir("reconstructing", progress=0, device=dispositivo, detail="Cargando vistas y máscaras")
    xyz, rgb = puntos_dispersos(modelo)
    dentro = np.all(np.abs(xyz - centro) <= radio, axis=1)
    guardar_glb(salida / "dispersa.glb", xyz[dentro], rgb[dentro], orientacion)
    emitir("reconstructing", preview="dispersa.glb")

    vistas = cargar_vistas(nombres, camaras, rutas.imagenes, rutas.mascaras, config.densa.lado_max)
    motor = nucleo.motor()
    total = len(vistas)
    cada = max(1, total // VISTAS_PREVIAS)
    previa_cfg = replace(config.densa, divisiones_voxel=min(192, config.densa.divisiones_voxel))

    def progreso(hechas: int, total: int, profs: np.ndarray) -> None:
        # Los mapas de profundidad ocupan el 0-90 % de la etapa.
        campos = {"progress": int(90 * hechas / total),
                  "detail": f"Mapa de profundidad {hechas} de {total} ({dispositivo.upper()})"}
        if hechas % cada == 0 and hechas < total:
            # Nube parcial sin filtro de consistencia: muestra cómo crece la reconstrucción.
            xyz, rgb = nube_desde_mapas(vistas[:hechas], profs[:hechas], centro, radio, previa_cfg, motor)
            if len(xyz) >= 100:
                nombre = f"parcial-{hechas}.glb"
                guardar_glb(salida / nombre, xyz, rgb, orientacion)
                campos.update(preview=nombre, points=len(xyz))
        emitir("reconstructing", **campos)

    # Nube densa: mapas de profundidad -> filtro de consistencia -> puntos.
    inicio = time.monotonic()
    crudos = mapas_profundidad(vistas, centro, radio, config.densa, motor, progreso)
    d = config.densa
    emitir("reconstructing", progress=92, detail="Filtro de consistencia entre vistas")
    profs = filtrar_mapas(vistas, crudos, centro, motor, vecinos=d.vecinos_consistencia, umbral_px=d.umbral_px,
                          umbral_rel=d.umbral_rel, consistentes_min=d.consistentes_min)
    emitir("reconstructing", progress=96, detail="Retroproyectando a 3D y limpiando puntos aislados")
    xyz, rgb = nube_desde_mapas(vistas, profs, centro, radio, config.densa, motor)
    segundos_nube = time.monotonic() - inicio
    if len(xyz) < 100:
        raise RuntimeError("La nube densa quedó casi vacía. Revisa las máscaras y la caja.")
    guardar_ply(salida / "nube.ply", xyz, rgb, transformacion=orientacion)
    guardar_glb(salida / "nube.glb", xyz, rgb, orientacion)
    guardar_xyz(salida / "nube.xyz", xyz, orientacion)
    emitir("meshing", preview="nube.glb", points=len(xyz), progress=None, detail="Filtro amplio de los mapas")

    # Malla: los mismos mapas con un filtro más amplio -> fusión TSDF -> Surface Nets.
    inicio = time.monotonic()
    m = config.malla
    profs = filtrar_mapas(vistas, crudos, centro, motor, vecinos=d.vecinos_consistencia, umbral_px=m.umbral_px,
                          umbral_rel=m.umbral_rel, consistentes_min=m.consistentes_min)
    malla = malla_desde_mapas(vistas, profs, centro, radio, m, motor, _avisos("meshing"))
    segundos_malla = time.monotonic() - inicio
    if len(malla.caras) == 0:
        raise RuntimeError("No se pudo formar la malla. Revisa las máscaras y la caja.")

    emitir("publishing", detail="Guardando PLY, GLB y OBJ")
    guardar_ply(salida / "malla.ply", malla.vertices, malla.colores, malla.caras, orientacion)
    guardar_glb(salida / "malla.glb", malla.vertices, malla.colores, orientacion, malla.caras, malla.normales)
    guardar_obj(salida / "malla.obj", malla.vertices, malla.colores, malla.caras, orientacion)
    pico = max(resource.getrusage(r).ru_maxrss for r in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    emitir("done", preview="malla.glb", points=len(xyz), triangles=len(malla.caras), progress=100, detail=None,
           denseSeconds=round(segundos_nube, 1), meshSeconds=round(segundos_malla, 1),
           peakProcessRamMiB=round(pico / 1024))


def ejecutar(carpeta: Path, modo: str) -> None:
    """Ejecuta una fase para el trabajo en ``carpeta``."""
    rutas = RutasTrabajo(carpeta)
    if modo == "preparar":
        preparar(rutas, Config.perfil("normal"))
    else:
        intento = int(leer_json(rutas.estado, {}).get("attempt", 1))
        reconstruir(rutas, Config.perfil("ligero" if modo == "ligero" else "normal"), intento)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Genera una nube de puntos a partir de un video.")
    parser.add_argument("trabajo", type=Path, help="carpeta del trabajo (contiene el archivo 'video')")
    parser.add_argument("modo", choices=MODOS)
    args = parser.parse_args(argv)
    try:
        ejecutar(args.trabajo.resolve(), args.modo)
    except ErrorCaptura as exc:
        emitir("recapture", error=str(exc))
        sys.exit(2)


if __name__ == "__main__":
    main()
