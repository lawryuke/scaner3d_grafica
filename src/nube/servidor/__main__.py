"""Arranque del procesador: ``python -m nube.servidor``.

Variables de entorno:
    NUBE_HOST           dirección de escucha (127.0.0.1)
    NUBE_PUERTO         puerto (8080)
    NUBE_DATOS          carpeta de trabajos (./datos)
    NUBE_LIMITE_S       tiempo máximo por etapa en segundos (5400)
    NUBE_RETENCION_DIAS borra trabajos inactivos tras N días (0 = nunca)
    NUBE_DISPOSITIVO    cuda | cpu | auto
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

from waitress import serve

from nube import nucleo
from nube.servidor.almacen import Almacen
from nube.servidor.app import FRAGMENTO, crear_app
from nube.servidor.cola import Cola


def main() -> None:
    almacen = Almacen(Path(os.getenv("NUBE_DATOS", "datos")))
    # Un candado de archivo impide dos servidores sobre la misma carpeta.
    candado = (almacen.raiz / ".servidor.lock").open("a")
    try:
        fcntl.flock(candado, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Ya hay un servidor usando {almacen.raiz}.") from None

    cola = Cola(almacen, float(os.getenv("NUBE_LIMITE_S", "5400")), float(os.getenv("NUBE_RETENCION_DIAS", "0")))
    cola.recuperar()
    cola.iniciar()

    host = os.getenv("NUBE_HOST", "127.0.0.1")
    puerto = int(os.getenv("NUBE_PUERTO", "8080"))
    print(f"API nube_puntos en http://{host}:{puerto} · {nucleo.descripcion()}", flush=True)
    # Waitress rechaza cuerpos iguales a su límite; Flask aplica el límite exacto.
    serve(crear_app(almacen, cola), host=host, port=puerto, threads=16, max_request_body_size=FRAGMENTO + 1)


if __name__ == "__main__":
    main()
