"""Acceso al núcleo C++/CUDA.

El módulo compilado ``nube._nucleo`` ofrece dos implementaciones con la misma
interfaz: ``cpu`` y ``cuda``. Este archivo elige la mejor disponible para que el
resto del código no tenga que preocuparse por ello.

Ejemplo::

    from nube import nucleo
    motor = nucleo.motor()          # CUDA si hay GPU, si no CPU
    prof, conf = motor.barrido_planos(ref, fuentes, M, b, 0.5, 3.0)
"""

from __future__ import annotations

import os
from types import ModuleType

from nube import _nucleo

MAX_FUENTES: int = _nucleo.MAX_FUENTES


def cuda_disponible() -> bool:
    """Indica si el núcleo se compiló con CUDA y hay una GPU utilizable."""
    return bool(_nucleo.CUDA_COMPILADO) and _nucleo.cuda.disponible()


def motor(preferencia: str | None = None) -> ModuleType:
    """Devuelve la implementación a usar.

    ``preferencia`` puede ser ``"cuda"``, ``"cpu"`` o ``None`` (automático).
    También se puede fijar con la variable de entorno ``NUBE_DISPOSITIVO``.
    """
    eleccion = (preferencia or os.getenv("NUBE_DISPOSITIVO") or "auto").lower()
    if eleccion == "cpu":
        return _nucleo.cpu
    if eleccion == "cuda":
        if not cuda_disponible():
            raise RuntimeError("Se pidió CUDA, pero no hay GPU o el núcleo se compiló sin CUDA.")
        return _nucleo.cuda
    return _nucleo.cuda if cuda_disponible() else _nucleo.cpu


def descripcion() -> str:
    """Texto breve sobre la implementación activa (útil en registros)."""
    activo = "cuda" if motor() is getattr(_nucleo, "cuda", None) else "cpu"
    return f"núcleo nube: compilado con CUDA={_nucleo.CUDA_COMPILADO}, en uso={activo}"
