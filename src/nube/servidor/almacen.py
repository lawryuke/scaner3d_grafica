"""Almacén de trabajos en disco.

Cada trabajo es una carpeta con ``estado.json``. Todas las lecturas y
escrituras del estado pasan por un único ``threading.Condition``: así las
peticiones HTTP, la cola y los flujos SSE ven siempre un estado coherente, y
quien espera cambios (SSE, cola) se despierta con ``notify_all``.

Los nombres de los campos del estado están en inglés porque forman parte de la
API HTTP que consume el cliente web (ver docs/API.md).
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from nube.trabajo import RutasTrabajo, guardar_json

PATRON_ID = re.compile(r"[a-f0-9]{32}")
PATRON_PROPIETARIO = re.compile(r"[a-f0-9]{64}")
# Etapas en las que no corre ningún proceso de cálculo.
ETAPAS_EN_REPOSO = {"uploading", "review", "done", "failed", "recapture"}


class Almacen:
    """Crea, lee, actualiza y elimina trabajos dentro de ``raiz``."""

    def __init__(self, raiz: Path):
        self.raiz = raiz.resolve()
        self.raiz.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.cambios = threading.Condition()  # protege el estado y avisa de cambios

    # ----- rutas e identificadores -------------------------------------------------
    def rutas(self, id: str) -> RutasTrabajo:
        if not PATRON_ID.fullmatch(id):
            raise KeyError(id)
        return RutasTrabajo(self.raiz / id)

    def existe(self, id: str) -> bool:
        return PATRON_ID.fullmatch(id) is not None and self.rutas(id).estado.is_file()

    def ids(self) -> list[str]:
        return [p.parent.name for p in self.raiz.glob("*/estado.json")]

    # ----- estado ------------------------------------------------------------------
    def leer(self, id: str) -> dict[str, Any]:
        return json.loads(self.rutas(id).estado.read_text())

    def actualizar(self, id: str, **campos: Any) -> dict[str, Any]:
        """Mezcla ``campos`` en el estado, incrementa la revisión y avisa del cambio.

        También acumula el tiempo pasado en cada etapa (``stageSeconds``).
        """
        with self.cambios:
            rutas = self.rutas(id)
            estado = self.leer(id) if rutas.estado.exists() else {"revision": 0}
            ahora = time.time()
            nueva = campos.get("stage")
            if nueva and nueva != estado.get("stage"):
                if "stageSince" in estado:
                    totales = estado.setdefault("stageSeconds", {})
                    anterior = estado["stage"]
                    totales[anterior] = round(totales.get(anterior, 0) + ahora - estado["stageSince"], 2)
                estado["stageSince"] = ahora
            if campos.get("preview") and not estado.get("firstPreviewAt"):
                estado["firstPreviewAt"] = ahora
            estado.update(campos, revision=estado["revision"] + 1, updated=ahora)
            guardar_json(rutas.estado, estado)
            self.cambios.notify_all()
            return estado

    def crear(self, propietario: str, tamano: int, huella: str) -> str:
        """Crea un trabajo vacío en etapa ``uploading`` y devuelve su id."""
        id = secrets.token_hex(16)
        self.rutas(id).raiz.mkdir(mode=0o700)
        self.actualizar(id, owner=propietario, stage="uploading", size=tamano, digest=huella,
                        created=time.time(), preview=None, error=None)
        return id

    def eliminar(self, id: str) -> None:
        with self.cambios:
            shutil.rmtree(self.rutas(id).raiz)
            self.cambios.notify_all()

    # ----- vista pública -------------------------------------------------------------
    def publico(self, id: str) -> dict[str, Any]:
        """Estado que se envía al cliente: sin propietario ni pid, con el avance de subida."""
        rutas = self.rutas(id)
        estado = self.leer(id)
        estado.pop("owner", None)
        estado.pop("pid", None)
        if rutas.calibracion.is_file():
            estado["calibration"] = json.loads(rutas.calibracion.read_text())
        estado["id"] = id
        estado["now"] = time.time()  # el cliente corrige con esto la diferencia de relojes
        estado["offset"] = rutas.video.stat().st_size if rutas.video.exists() else 0
        return estado

    def es_propietario(self, id: str, token: str) -> bool:
        return (
            self.existe(id)
            and PATRON_PROPIETARIO.fullmatch(token or "") is not None
            and secrets.compare_digest(self.leer(id)["owner"], token)
        )
