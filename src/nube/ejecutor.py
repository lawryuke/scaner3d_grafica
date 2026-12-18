"""Ejecutor: procesa en este PC cada video recibido y muestra cada paso en la terminal.

    python -m nube.ejecutor                  # espera videos en recibidos/ y los procesa en orden
    python -m nube.ejecutor video.mp4 ...    # procesa esos videos y termina

Por cada video deja en ``resultados/<nombre>/``::

    malla.obj    malla: vértices + triángulos (texto)
    nube.xyz     nube densa: solo puntos "x y z", sin conectividad (texto)
    malla.ply, malla.glb, nube.ply, nube.glb    lo mismo, con color, en binario
    proceso/     intermedios (fotogramas, COLMAP, máscaras) y registro.log

Las máscaras automáticas se aceptan sin revisión. Cada fase corre en un proceso
aparte (``python -m nube.pipeline``) y sus eventos ``NUBE {...}`` se traducen aquí
a líneas legibles.

Variables de entorno: NUBE_RECIBIDOS (./recibidos), NUBE_RESULTADOS (./resultados),
NUBE_DISPOSITIVO (cuda | cpu | auto).
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

from nube.eventos import interpretar
from nube.trabajo import RutasTrabajo

ETAPAS = {
    "extracting": "Extrayendo fotogramas nítidos del video (FFmpeg)",
    "calibrating": "Calibrando las cámaras (COLMAP)",
    "segmenting": "Separando el objeto del fondo (máscaras GrabCut)",
    "reconstructing": "Calculando la nube densa (mapas de profundidad)",
    "meshing": "Construyendo la malla (TSDF + Surface Nets)",
    "publishing": "Guardando los archivos",
}
CORTAS = {"extracting": "fotogramas", "calibrating": "cámaras", "segmenting": "máscaras",
          "reconstructing": "nube", "meshing": "malla", "publishing": "archivos"}
FINALES = ("malla.obj", "nube.xyz", "malla.ply", "malla.glb", "nube.ply", "nube.glb")
DESCRIPCION = {"malla.obj": "malla: vértices + triángulos", "nube.xyz": "nube densa: solo puntos"}
VISOR = Path(__file__).resolve().parents[2] / "visor" / "visor"
_CONTADOR = re.compile(r"\b(\d+) de (\d+)\b")
_SIN_MEMORIA = re.compile(r"out of memory|cudaErrorMemoryAllocation|bad_alloc|MemoryError", re.IGNORECASE)


def _hora() -> str:
    return time.strftime("%H:%M:%S")


def _duracion(segundos: float) -> str:
    if segundos < 60:
        return f"{segundos:.1f} s".replace(".", ",")
    minutos, s = divmod(round(segundos), 60)
    return f"{minutos} min {s} s"


def _tamano(bytes_: int) -> str:
    return f"{bytes_ / 1e6:.1f} MB".replace(".", ",")


def _miles(n: int) -> str:
    return f"{n:,}".replace(",", " ")


class Consola:
    """Escribe el avance. En una terminal, los contadores ("Silueta 3 de 47") se
    actualizan en la misma línea; redirigido a un archivo, se anotan cada 10 %."""

    def __init__(self):
        self.tty = sys.stdout.isatty()
        self.abierta = False  # hay una línea de contador sin salto de línea

    def _cerrar(self) -> None:
        if self.abierta:
            print(flush=True)
            self.abierta = False

    def linea(self, texto: str = "") -> None:
        self._cerrar()
        print(f"[{_hora()}] {texto}" if texto else "", flush=True)

    def texto(self, texto: str) -> None:
        self._cerrar()
        print(texto, flush=True)

    def detalle(self, texto: str) -> None:
        contador = _CONTADOR.search(texto)
        if not contador:
            self.linea(f"    · {texto}")
        elif self.tty:
            print(f"\r\033[K[{_hora()}]     · {texto}", end="", flush=True)
            self.abierta = True
        else:
            hechas, total = int(contador[1]), int(contador[2])
            if hechas == total or 10 * hechas // total != 10 * (hechas - 1) // total:
                self.linea(f"    · {texto}")


class Ejecutor:
    """Procesa videos uno a uno y traduce los eventos del pipeline a texto."""

    def __init__(self, resultados: Path, ligero: bool):
        self.resultados = resultados
        self.ligero = ligero
        self.consola = Consola()
        self.proceso: subprocess.Popen | None = None

    # ----- un video -----------------------------------------------------------------
    def procesar(self, video: Path, mover: bool) -> bool:
        """Procesa ``video``. Si ``mover``, lo traslada a su carpeta de trabajo."""
        destino = _carpeta_libre(self.resultados, video.stem)
        rutas = RutasTrabajo(destino / "proceso")
        rutas.raiz.mkdir(parents=True)
        c = self.consola
        c.texto(f"\n══ {video.name} ({_tamano(video.stat().st_size)}) " + "═" * 30)
        c.linea(f"Resultados en {destino}")
        if mover:
            shutil.move(video, rutas.video)
        else:
            rutas.video.symlink_to(video.resolve())

        self.etapa, self.detalle, self.final, self.error = None, None, None, None
        self.tiempos: dict[str, float] = {}
        inicio = time.monotonic()
        try:
            ok = self._fases(rutas)
        except KeyboardInterrupt:
            if mover:  # se devuelve a la cola para procesarlo la próxima vez
                shutil.move(rutas.video, video)
                shutil.rmtree(destino, ignore_errors=True)
                c.linea(f"Interrumpido: {video.name} vuelve a {video.parent}")
            raise
        self._cerrar_etapa()
        if not ok:
            (destino / "ERROR.txt").write_text(self.error + "\n")
            c.linea(f"✗ Falló: {self.error}")
            c.linea(f"  Registro completo: {rutas.raiz / 'registro.log'}")
            return False

        salida = rutas.intento(1)
        for nombre in FINALES:
            shutil.move(salida / nombre, destino / nombre)
        self._resumen(video, destino, time.monotonic() - inicio)
        return True

    def _fases(self, rutas: RutasTrabajo) -> bool:
        codigo, salida = self._correr(rutas, "preparar")
        if codigo:
            self.error = self.error or _ultimo_error(salida)
            return False
        self.consola.linea("    · Máscaras automáticas aceptadas (sin revisión manual)")
        modo = "ligero" if self.ligero else "nube"
        codigo, salida = self._correr(rutas, modo)
        if codigo and modo == "nube" and _SIN_MEMORIA.search("\n".join(salida)):
            self.consola.linea("    · Sin memoria suficiente: se repite con el perfil ligero")
            self._cerrar_etapa()
            codigo, salida = self._correr(rutas, "ligero")
        if codigo or self.final is None:
            self.error = self.error or _ultimo_error(salida)
            return False
        return True

    def _correr(self, rutas: RutasTrabajo, modo: str) -> tuple[int, list[str]]:
        """Ejecuta una fase del pipeline; devuelve el código de salida y las últimas líneas."""
        ultimas: deque[str] = deque(maxlen=40)
        with (rutas.raiz / "registro.log").open("a") as registro:
            self.proceso = subprocess.Popen(
                [sys.executable, "-u", "-m", "nube.pipeline", str(rutas.raiz), modo],
                env=dict(os.environ, OPENBLAS_NUM_THREADS="2"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                start_new_session=True,  # Ctrl+C lo recibe el ejecutor, que lo detiene con orden
            )
            try:
                for linea in self.proceso.stdout:
                    registro.write(linea)
                    evento = interpretar(linea)
                    if evento is not None:
                        self._evento(evento)
                    elif linea.strip():
                        ultimas.append(linea.rstrip())
                return self.proceso.wait(), list(ultimas)
            finally:
                self.detener()

    def detener(self) -> None:
        """Termina el proceso del pipeline (y sus hijos) si sigue vivo."""
        if self.proceso is not None and self.proceso.poll() is None:
            os.killpg(self.proceso.pid, signal.SIGTERM)
            self.proceso.wait()
        self.proceso = None

    # ----- eventos del pipeline -----------------------------------------------------
    def _evento(self, evento: dict) -> None:
        etapa = evento["stage"]
        if etapa == "recapture":
            self.error = "El video no sirve: " + evento.get("error", "graba otra toma.")
            return
        if etapa == "done":
            self.final = evento
            return
        if etapa not in ETAPAS:
            return  # "review": sin revisión manual
        if etapa != self.etapa:
            self._cerrar_etapa()
            self.etapa, self.detalle, self.inicio_etapa = etapa, None, time.monotonic()
            titulo = ETAPAS[etapa]
            if evento.get("device"):
                titulo += f" en {'GPU (CUDA)' if evento['device'] == 'cuda' else 'CPU'}"
            numero = list(ETAPAS).index(etapa) + 1
            self.consola.linea(f"{numero}/{len(ETAPAS)} {titulo}")
        detalle = evento.get("detail")
        if detalle and detalle != self.detalle:
            self.detalle = detalle
            self.consola.detalle(detalle)

    def _cerrar_etapa(self) -> None:
        if self.etapa is not None:
            self.tiempos[self.etapa] = self.tiempos.get(self.etapa, 0) + time.monotonic() - self.inicio_etapa
            self.etapa = None

    def _resumen(self, video: Path, destino: Path, segundos: float) -> None:
        c, f = self.consola, self.final
        c.linea(f"✓ {video.name} listo en {_duracion(segundos)}: "
                f"{_miles(f['points'])} puntos, {_miles(f['triangles'])} triángulos")
        c.texto("    Etapas: " + " · ".join(f"{CORTAS[e]} {_duracion(s)}" for e, s in self.tiempos.items()))
        c.texto(f"    Carpeta: {destino}/")
        for nombre in FINALES:
            nota = DESCRIPCION.get(nombre, "")
            c.texto(f"      {nombre:<10} {_tamano((destino / nombre).stat().st_size):>9}  {nota}")
        visor = str(VISOR) if VISOR.exists() else "visor/visor  (compílalo antes: make -C visor)"
        c.texto(f"    Ver la malla: {visor} {destino / 'malla.obj'}")
        c.texto(f"    Ver la nube:  {visor} {destino / 'nube.xyz'}")

    # ----- vigilancia de la carpeta -------------------------------------------------
    def vigilar(self, recibidos: Path) -> None:
        """Procesa, del más antiguo al más nuevo, cada video que aparece en ``recibidos``."""
        esperando = False
        while True:
            # Un archivo modificado hace menos de 3 s puede estar copiándose todavía.
            pendientes = sorted((p for p in recibidos.iterdir() if p.is_file() and not p.name.startswith(".")
                                 and time.time() - p.stat().st_mtime > 3), key=lambda p: p.stat().st_mtime)
            if not pendientes:
                if not esperando:
                    self.consola.linea(f"Esperando videos en {recibidos}/ … (Ctrl+C para salir)")
                    esperando = True
                time.sleep(2)
                continue
            esperando = False
            try:
                self.procesar(pendientes[0], mover=True)
            except (OSError, RuntimeError) as exc:  # un video roto no detiene la vigilancia
                self.consola.linea(f"✗ Error con {pendientes[0].name}: {exc}")


def _carpeta_libre(raiz: Path, nombre: str) -> Path:
    """``raiz/<nombre>`` o ``raiz/<nombre>-2``, ``-3``... la primera que no exista."""
    nombre = re.sub(r"[^A-Za-z0-9_-]+", "_", nombre).strip("_") or "video"
    ruta, n = raiz / nombre, 2
    while ruta.exists():
        ruta, n = raiz / f"{nombre}-{n}", n + 1
    return ruta


def _ultimo_error(lineas: list[str]) -> str:
    return lineas[-1][-500:] if lineas else "El proceso terminó con error (ver registro.log)."


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Procesa videos y genera malla.obj y nube.xyz.")
    parser.add_argument("videos", nargs="*", type=Path, help="videos a procesar (sin ellos, vigila la carpeta)")
    parser.add_argument("--recibidos", type=Path, default=Path(os.getenv("NUBE_RECIBIDOS", "recibidos")))
    parser.add_argument("--resultados", type=Path, default=Path(os.getenv("NUBE_RESULTADOS", "resultados")))
    parser.add_argument("--ligero", action="store_true", help="menor resolución: más rápido, útil sin GPU")
    args = parser.parse_args(argv)

    from nube import nucleo

    resultados = args.resultados.resolve()
    resultados.mkdir(parents=True, exist_ok=True)
    ejecutor = Ejecutor(resultados, args.ligero)
    gpu = nucleo.motor() is not nucleo._nucleo.cpu
    print(f"Ejecutor nube_puntos · cálculo en {'GPU (CUDA)' if gpu else 'CPU'}"
          + (" · perfil ligero" if args.ligero else ""), flush=True)
    if not gpu and not args.ligero:
        print("  Sin GPU la nube densa tarda varios minutos; --ligero la acelera.", flush=True)
    print(f"  Resultados en {resultados}/", flush=True)
    try:
        if args.videos:
            fallos = 0
            for video in args.videos:
                if not video.is_file():
                    print(f"No existe el video {video}", file=sys.stderr)
                    fallos += 1
                elif not ejecutor.procesar(video, mover=False):
                    fallos += 1
            sys.exit(1 if fallos else 0)
        recibidos = args.recibidos.resolve()
        recibidos.mkdir(parents=True, exist_ok=True)
        candado = (recibidos / ".ejecutor.lock").open("a")
        try:
            fcntl.flock(candado, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Ya hay un ejecutor vigilando {recibidos}.") from None
        ejecutor.vigilar(recibidos)
    except KeyboardInterrupt:
        ejecutor.detener()
        print("\nEjecutor detenido.", flush=True)


if __name__ == "__main__":
    main()
