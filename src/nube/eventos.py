"""Comunicación del avance entre el proceso de cálculo y el servidor.

El pipeline corre en un proceso aparte. Cada cambio de etapa se imprime como
una línea ``NUBE {json}`` en la salida estándar; el servidor la lee y
actualiza el estado del trabajo.
"""

from __future__ import annotations

import json
from typing import Any

PREFIJO = "NUBE "


class ErrorCaptura(Exception):
    """El video no sirve y hay que grabar otra toma (no es un fallo técnico)."""


def emitir(etapa: str, **campos: Any) -> None:
    """Publica la etapa actual y campos adicionales (avance, avisos...)."""
    print(PREFIJO + json.dumps({"stage": etapa, **campos}), flush=True)


def interpretar(linea: str) -> dict[str, Any] | None:
    """Devuelve el evento contenido en una línea, o ``None`` si no es un evento."""
    if not linea.startswith(PREFIJO):
        return None
    return json.loads(linea[len(PREFIJO):])
