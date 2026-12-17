"""Organización de archivos de un trabajo.

Cada video subido es un *trabajo* con su propia carpeta. Centralizar aquí los
nombres evita rutas escritas a mano en el resto del código::

    <id>/
      estado.json          estado público del trabajo (lo escribe el servidor)
      video                archivo subido
      fotogramas/          vistas nítidas extraídas del video
      manifiesto.json      lista de fotogramas elegidos
      colmap/              base de datos, modelo disperso e imágenes rectificadas
      calibracion.json     resumen de la calibración
      mascaras/            silueta del objeto en cada vista (editable)
      vistas.json          nombres de las vistas en revisión
      caja.json            caja fijada por el usuario (opcional)
      caja-vista.json      caja mostrada en la revisión, con sus proyecciones
      intentos/<n>/        resultados de cada ejecución (nube.ply, nube.glb, ...)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RutasTrabajo:
    """Rutas de los archivos de un trabajo."""

    raiz: Path

    @property
    def estado(self) -> Path:
        return self.raiz / "estado.json"

    @property
    def video(self) -> Path:
        return self.raiz / "video"

    @property
    def fotogramas(self) -> Path:
        return self.raiz / "fotogramas"

    @property
    def manifiesto(self) -> Path:
        return self.raiz / "manifiesto.json"

    @property
    def colmap(self) -> Path:
        return self.raiz / "colmap"

    @property
    def rectificado(self) -> Path:
        """Imágenes sin distorsión (``images/``) y su modelo (``sparse/``)."""
        return self.colmap / "rectificado"

    @property
    def imagenes(self) -> Path:
        return self.rectificado / "images"

    @property
    def calibracion(self) -> Path:
        return self.raiz / "calibracion.json"

    @property
    def mascaras(self) -> Path:
        return self.raiz / "mascaras"

    @property
    def vistas(self) -> Path:
        return self.raiz / "vistas.json"

    @property
    def caja(self) -> Path:
        return self.raiz / "caja.json"

    @property
    def caja_vista(self) -> Path:
        return self.raiz / "caja-vista.json"

    def intento(self, numero: int) -> Path:
        return self.raiz / "intentos" / str(numero)


def guardar_json(ruta: Path, valor: Any) -> None:
    """Escribe JSON de forma atómica (archivo temporal + renombrar)."""
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(valor, indent=2))
    temporal.replace(ruta)


def leer_json(ruta: Path, defecto: Any = None) -> Any:
    """Lee un JSON o devuelve ``defecto`` si el archivo no existe."""
    return json.loads(ruta.read_text()) if ruta.exists() else defecto
