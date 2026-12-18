"""Servidor receptor: el celular (o cualquier navegador) solo envía el video.

No procesa nada. Guarda cada video completo en la carpeta de recibidos, donde lo
toma el ejecutor (``python -m nube.ejecutor``), que muestra el avance en la terminal.
También entrega los resultados terminados, para verlos desde otro equipo por
Tailscale con ``scripts/ver.sh``.

    python -m nube.receptor

Rutas:
    GET  /               página para grabar o elegir un video y enviarlo
    GET  /subidas/<id>   bytes ya recibidos de una subida (para reanudarla)
    PUT  /subidas/<id>   un fragmento: ?offset=N&total=T&nombre=archivo.mp4
    GET  /health         comprobación del servicio
    GET  /resultados                     videos procesados y sus archivos
    GET  /resultados/<nombre>/<archivo>  malla.obj, nube.xyz, malla.ply, ...

El video llega en fragmentos de 8 MiB. Si se corta la red, la página pregunta
cuánto llegó y sigue desde ahí. Mientras está incompleto vive en
``recibidos/.parciales/``, así el ejecutor nunca toma un video a medias.

Variables de entorno:
    NUBE_RECEPTOR_HOST    dirección de escucha (0.0.0.0: accesible desde la red local)
    NUBE_RECEPTOR_PUERTO  puerto (8090)
    NUBE_RECIBIDOS        carpeta de videos recibidos (./recibidos)
    NUBE_RESULTADOS       carpeta de resultados del ejecutor (./resultados)

No tiene autenticación: úsalo solo en tu red local o por Tailscale, nunca en Internet.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file

FRAGMENTO = 8 * 1024**2
PAGINA = Path(__file__).with_name("receptor.html")
RESULTADOS = ("malla.obj", "nube.xyz", "malla.ply", "malla.glb", "nube.ply", "nube.glb")
_ID = re.compile(r"[A-Za-z0-9_-]{8,100}")
_NOMBRE = re.compile(r"[A-Za-z0-9_-]{1,80}")


def nombre_libre(carpeta: Path, original: str) -> Path:
    """Ruta en ``carpeta`` con un nombre seguro derivado de ``original`` y que no exista."""
    base = Path(Path(original).name)
    tallo = re.sub(r"[^A-Za-z0-9_-]+", "_", base.stem).strip("_")[:60] or "video"
    extension = re.sub(r"[^A-Za-z0-9]", "", base.suffix)[:8].lower() or "mp4"
    ruta, n = carpeta / f"{tallo}.{extension}", 2
    while ruta.exists():
        ruta, n = carpeta / f"{tallo}-{n}.{extension}", n + 1
    return ruta


def crear_app(recibidos: Path, resultados: Path | None = None) -> Flask:
    """Aplicación Flask que guarda los videos subidos en ``recibidos`` y entrega
    los archivos terminados de ``resultados``."""
    parciales = recibidos / ".parciales"
    parciales.mkdir(parents=True, exist_ok=True)
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = FRAGMENTO
    candado = threading.Lock()  # las escrituras de fragmentos no se mezclan

    def rutas(id: str) -> tuple[Path, Path]:
        """Archivo parcial y marca de subida terminada de ``id``."""
        if not _ID.fullmatch(id):
            abort(404)
        return parciales / id, parciales / f"{id}.hecho"

    def terminada(marca: Path) -> dict:
        datos = json.loads(marca.read_text())
        return {"offset": datos["total"], "completo": True, "archivo": datos["archivo"]}

    @app.get("/")
    def pagina():
        return send_file(PAGINA, mimetype="text/html", max_age=0)

    @app.get("/health")
    def salud():
        return {"ok": True}

    @app.get("/subidas/<id>")
    def consultar(id: str):
        parcial, marca = rutas(id)
        with candado:
            if marca.exists():
                return terminada(marca)
            return {"offset": parcial.stat().st_size if parcial.exists() else 0, "completo": False}

    @app.put("/subidas/<id>")
    def subir(id: str):
        parcial, marca = rutas(id)
        try:
            offset, total = int(request.args["offset"]), int(request.args["total"])
        except (KeyError, ValueError):
            abort(400)
        datos = request.get_data(cache=False)
        if total <= 0 or offset < 0 or offset + len(datos) > total:
            abort(400)
        with candado:
            if marca.exists():
                return terminada(marca)  # la respuesta del último fragmento se perdió
            actual = parcial.stat().st_size if parcial.exists() else 0
            if offset != actual:
                return jsonify(offset=actual, completo=False), 409
            with parcial.open("ab") as archivo:
                archivo.write(datos)
            actual += len(datos)
            if actual < total:
                return {"offset": actual, "completo": False}
            destino = nombre_libre(recibidos, request.args.get("nombre", "video.mp4"))
            parcial.replace(destino)  # aparece completo de una vez para el ejecutor
            marca.write_text(json.dumps({"archivo": destino.name, "total": total}))
        print(f"Recibido {destino.name} ({total / 1e6:.1f} MB) -> {destino}", flush=True)
        return {"offset": total, "completo": True, "archivo": destino.name}

    @app.get("/resultados")
    def listar_resultados():
        if resultados is None or not resultados.is_dir():
            return {"resultados": []}
        lista = []
        for carpeta in sorted(resultados.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            archivos = [n for n in RESULTADOS if (carpeta / n).is_file()]
            if _NOMBRE.fullmatch(carpeta.name) and archivos:
                lista.append({"nombre": carpeta.name, "archivos": archivos})
        return {"resultados": lista}

    @app.get("/resultados/<nombre>/<archivo>")
    def descargar_resultado(nombre: str, archivo: str):
        if resultados is None or not _NOMBRE.fullmatch(nombre) or archivo not in RESULTADOS:
            abort(404)
        ruta = resultados / nombre / archivo
        if not ruta.is_file():
            abort(404)
        return send_file(ruta, as_attachment=True, download_name=archivo, max_age=0)

    return app


def _direcciones() -> list[str]:
    """IPv4 de este equipo en la red local (y Tailscale), para abrir la página desde el celular."""
    try:
        salida = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [ip for ip in salida.split() if ":" not in ip and not ip.startswith("127.")]


def main() -> None:
    from waitress import serve

    recibidos = Path(os.getenv("NUBE_RECIBIDOS", "recibidos")).resolve()
    resultados = Path(os.getenv("NUBE_RESULTADOS", "resultados")).resolve()
    host = os.getenv("NUBE_RECEPTOR_HOST", "0.0.0.0")
    puerto = int(os.getenv("NUBE_RECEPTOR_PUERTO", "8090"))
    app = crear_app(recibidos, resultados)
    print(f"Receptor de videos escuchando en {host}:{puerto}", flush=True)
    print(f"Los videos se guardan en {recibidos}", flush=True)
    for ip in _direcciones() if host in {"0.0.0.0", ""} else [host]:
        red = "Tailscale" if ip.startswith("100.") else "red local"
        print(f"  Enviar video ({red}): http://{ip}:{puerto}", flush=True)
        if red == "Tailscale":
            print(f"  Ver resultados desde otro equipo: ./scripts/ver.sh {ip} <nombre>", flush=True)
    # Waitress rechaza cuerpos iguales a su límite; Flask aplica el límite exacto.
    serve(app, host=host, port=puerto, threads=8, max_request_body_size=FRAGMENTO + 1)


if __name__ == "__main__":
    main()
