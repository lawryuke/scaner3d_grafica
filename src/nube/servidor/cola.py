"""Cola de procesamiento: ejecuta los trabajos de uno en uno.

La GPU es un recurso único, así que un solo hilo toma el trabajo más antiguo en
etapa ``queued`` y lanza ``python -m nube.pipeline`` en un proceso aparte. Ese
proceso imprime eventos ``NUBE {...}`` que se copian al estado del trabajo.
Las demás líneas de salida (COLMAP, avisos) se guardan en ``registro.log`` y
las últimas se publican en el campo ``log`` para verlas en el cliente.
Un temporizador mata el proceso si supera el tiempo máximo.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from nube.eventos import interpretar
from nube.servidor.almacen import ETAPAS_EN_REPOSO, Almacen

LINEAS_REGISTRO = 14       # líneas de salida visibles en el cliente
INTERVALO_REGISTRO_S = 1.0  # como mucho una escritura del estado por segundo por el registro
_SIN_MEMORIA = re.compile(r"out of memory|cudaErrorMemoryAllocation|bad_alloc|MemoryError", re.IGNORECASE)


class Cola:
    """Hilo trabajador que procesa los trabajos en orden de llegada."""

    def __init__(self, almacen: Almacen, limite_s: float = 5400, retencion_dias: float = 0):
        self.almacen = almacen
        self.limite_s = limite_s
        self.retencion_s = retencion_dias * 86400
        self.ocupados: set[str] = set()  # trabajos con un proceso en curso

    # ----- ciclo de vida ------------------------------------------------------------
    def recuperar(self) -> None:
        """Al arrancar: detiene procesos huérfanos y reencola lo que quedó a medias."""
        for id in self.almacen.ids():
            estado = self.almacen.leer(id)
            pid = estado.get("pid")
            linea = Path(f"/proc/{pid}/cmdline")
            raiz = str(self.almacen.rutas(id).raiz).encode()
            if pid and linea.exists() and raiz in linea.read_bytes().split(b"\0"):
                os.killpg(pid, signal.SIGTERM)
            if estado["stage"] not in ETAPAS_EN_REPOSO | {"queued"}:
                self.almacen.actualizar(id, stage="queued", pid=None, queued=time.time())

    def iniciar(self) -> threading.Thread:
        hilo = threading.Thread(target=self._bucle, name="cola", daemon=True)
        hilo.start()
        return hilo

    # ----- bucle principal ----------------------------------------------------------
    def _bucle(self) -> None:
        ultima_limpieza = 0.0
        while True:
            with self.almacen.cambios:
                if self.retencion_s and time.time() - ultima_limpieza > 3600:
                    ultima_limpieza = time.time()
                    self._limpiar_antiguos()
                id = self._siguiente()
                if id is None:
                    self.almacen.cambios.wait(timeout=5)
                    continue
                estado = self.almacen.leer(id)
                modo = estado["mode"]
                self.ocupados.add(id)
                self.almacen.actualizar(id, stage="starting", attempt=estado.get("attempt", 0) + 1,
                                        preview=None, published=[], progress=0, detail=None,
                                        log=[], failedStage=None)
            try:
                self._ejecutar(id, modo)
            except Exception as exc:  # cualquier fallo deja el trabajo en "failed"
                self._fallar(id, str(exc))
            finally:
                with self.almacen.cambios:
                    self.ocupados.discard(id)
                    self.almacen.cambios.notify_all()

    def _fallar(self, id: str, error: str) -> None:
        """Pasa a ``failed`` y recuerda en qué etapa ocurrió el fallo."""
        etapa = self.almacen.leer(id)["stage"]
        self.almacen.actualizar(id, stage="failed", error=error,
                                failedStage=etapa if etapa != "failed" else None)

    def _siguiente(self) -> str | None:
        en_cola = [i for i in self.almacen.ids() if self.almacen.leer(i)["stage"] == "queued"]
        return min(en_cola, key=lambda i: self.almacen.leer(i)["queued"]) if en_cola else None

    def _limpiar_antiguos(self) -> None:
        ahora = time.time()
        for id in self.almacen.ids():
            estado = self.almacen.leer(id)
            if estado["stage"] in ETAPAS_EN_REPOSO and ahora - estado["updated"] > self.retencion_s:
                shutil.rmtree(self.almacen.rutas(id).raiz)

    # ----- ejecución de una fase ----------------------------------------------------
    def _ejecutar(self, id: str, modo: str) -> None:
        rutas = self.almacen.rutas(id)
        with (rutas.raiz / "registro.log").open("a") as registro:
            proceso = subprocess.Popen(
                [sys.executable, "-u", "-m", "nube.pipeline", str(rutas.raiz), modo],
                env=dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="4"),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                start_new_session=True,  # grupo propio: se puede matar con sus hijos
            )
            self.almacen.actualizar(id, pid=proceso.pid)
            vencido = threading.Event()

            def matar_si_vencido():
                if proceso.poll() is None:
                    vencido.set()
                    os.killpg(proceso.pid, signal.SIGKILL)

            reloj = threading.Timer(self.limite_s, matar_si_vencido)
            reloj.start()
            final, ultimo_error, salida = None, "Consulta el registro del proceso.", []
            visibles: deque[str] = deque(maxlen=LINEAS_REGISTRO)
            publicado = [time.monotonic(), False]  # último envío del registro, ¿hay líneas nuevas?

            def publicar_registro(forzar: bool = False) -> None:
                if publicado[1] and (forzar or time.monotonic() - publicado[0] >= INTERVALO_REGISTRO_S):
                    self.almacen.actualizar(id, log=list(visibles))
                    publicado[:] = [time.monotonic(), False]

            try:
                for linea in proceso.stdout:
                    registro.write(linea)
                    evento = interpretar(linea)
                    if evento is None:
                        if linea.strip():
                            ultimo_error = linea.strip()[-500:]
                            salida = (salida + [linea])[-50:]
                            visibles.append(linea.rstrip()[:240])
                            publicado[1] = True
                            publicar_registro()
                        continue
                    if evento.get("detail"):
                        visibles.append("▸ " + evento["detail"])
                    evento["log"] = list(visibles)
                    publicado[:] = [time.monotonic(), False]
                    if evento.get("preview"):
                        publicados = set(self.almacen.leer(id).get("published", []))
                        evento["published"] = sorted(publicados | {evento["preview"]})
                    actual = self.almacen.leer(id)["stage"]
                    if evento["stage"] == "recapture":
                        evento["failedStage"] = actual
                    if evento["stage"] != actual:
                        # Etapa nueva: el sub-paso y el porcentaje de la anterior ya no valen.
                        evento.setdefault("detail", None)
                        evento.setdefault("progress", None)
                    if evento["stage"] == "done":
                        final = evento  # se aplica solo si el proceso termina bien
                    else:
                        self.almacen.actualizar(id, **evento)
                publicar_registro(forzar=True)
                codigo = proceso.wait()
                if vencido.is_set():
                    raise RuntimeError("La etapa superó el tiempo máximo. Puedes reintentar el trabajo.")
                if codigo and self.almacen.leer(id)["stage"] != "recapture":
                    if modo == "nube" and _SIN_MEMORIA.search("".join(salida)):
                        # Sin memoria: se reintenta solo con el perfil ligero.
                        self.almacen.actualizar(id, stage="queued", mode="ligero", queued=time.time())
                    else:
                        self._fallar(id, ultimo_error)
                elif not codigo and modo != "preparar":
                    if final is None:
                        raise RuntimeError("El proceso terminó sin publicar la nube.")
                    self.almacen.actualizar(id, **final)
            finally:
                reloj.cancel()
                if proceso.poll() is None:
                    os.killpg(proceso.pid, signal.SIGTERM)
                    proceso.wait()
                self.almacen.actualizar(id, pid=None)
