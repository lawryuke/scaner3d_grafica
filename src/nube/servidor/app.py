"""API HTTP del procesador (Flask).

Es compatible con el cliente web copiado de ProbeSDF (carpeta ``cliente/``).
Resumen de rutas (detalle en docs/API.md):

    GET    /health                       estado del servicio
    POST   /jobs                         crear trabajo {size, digest}
    PATCH  /jobs/<id>/video              subir un fragmento (Upload-Offset)
    POST   /jobs/<id>/submit             encolar la preparación
    GET    /jobs, /jobs/<id>             historial y estado
    GET    /jobs/<id>/events             avance en tiempo real (SSE)
    GET    /jobs/<id>/frames             vistas extraídas del video (en cualquier etapa)
    GET    /jobs/<id>/frames/<n>         miniatura JPEG de una vista (con su silueta)
    GET    /jobs/<id>/views              vistas en revisión
    GET|PUT /jobs/<id>/views/<n>/<tipo>  imagen o máscara de una vista
    GET|PUT /jobs/<id>/box               caja de reconstrucción
    POST   /jobs/<id>/continue           confirmar revisión y generar nube y malla
    POST   /jobs/<id>/retry              reintentar un trabajo fallido
    GET    /jobs/<id>/artifacts/<nombre> descargar nube/malla en .ply / .glb
    DELETE /jobs/<id>                    eliminar

Seguridad: cada navegador recibe una cookie ``capture_owner`` y solo ve sus
trabajos. Las peticiones que modifican datos exigen la cabecera ``X-Capture: 1``
(un formulario de otro sitio no puede enviarla).
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import struct
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file

from nube.servidor.almacen import Almacen
from nube.servidor.cola import Cola
from nube.trabajo import guardar_json, leer_json

FRAGMENTO = 4 * 1024**2
NOMBRE_VISTA = re.compile(r"[0-9]{6}\.png")
ETAPAS_FINALES_SSE = {"done", "failed", "recapture", "review"}
ARTEFACTOS_FINALES = {"nube.ply", "nube.glb", "nube.xyz", "malla.ply", "malla.glb", "malla.obj"}


def crear_app(almacen: Almacen, cola: Cola) -> Flask:
    """Construye la aplicación Flask sobre un almacén y una cola dados."""
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = FRAGMENTO
    conexiones_sse = threading.BoundedSemaphore(6)
    cambios = almacen.cambios

    # ----- utilidades ---------------------------------------------------------------
    def propietario() -> str:
        return request.cookies.get("capture_owner", "")

    def propio(id: str):
        """Rutas del trabajo si pertenece a quien pregunta; 404 en otro caso."""
        if not almacen.es_propietario(id, propietario()):
            abort(404)
        return almacen.rutas(id)

    @app.before_request
    def exigir_cabecera():
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("X-Capture") != "1":
            abort(403)

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(409)
    @app.errorhandler(413)
    def error(exc):
        return jsonify(error=exc.description), exc.code

    # ----- servicio -----------------------------------------------------------------
    @app.get("/")
    @app.get("/health")
    def salud():
        from nube import nucleo
        return jsonify(service="nube_puntos", status="ready", cuda=nucleo.cuda_disponible())

    @app.get("/demo")
    def demo():
        # El cliente original consulta una escena de ejemplo; aquí no hay ninguna.
        return jsonify(available=False, poster=False)

    # ----- subida -------------------------------------------------------------------
    @app.post("/jobs")
    def crear():
        datos = request.get_json(silent=True) or {}
        tamano, huella = datos.get("size"), datos.get("digest", "")
        if not isinstance(huella, str) or not re.fullmatch("[0-9a-f]{64}", huella):
            abort(400, "Falta la huella SHA-256 del archivo.")
        if type(tamano) is not int or tamano <= 0:
            abort(400, "Falta el tamaño del video.")
        # Sin límite de tamaño: solo se exige espacio libre en el disco de datos.
        if tamano > shutil.disk_usage(almacen.raiz).free - 2 * 1024**3:
            abort(507, "No hay espacio en el disco del servidor para este video.")
        token = propietario()
        if not re.fullmatch("[a-f0-9]{64}", token):
            token = secrets.token_hex(32)
        id = almacen.crear(token, tamano, huella)
        respuesta = jsonify(almacen.publico(id))
        respuesta.set_cookie(
            "capture_owner", token, httponly=True, samesite="Strict", max_age=31536000,
            secure=request.is_secure or os.getenv("NUBE_COOKIE_SEGURA") == "1",
        )
        return respuesta, 201

    @app.patch("/jobs/<id>/video")
    def subir(id):
        rutas = propio(id)
        datos = request.get_data()
        with cambios:
            estado = almacen.publico(id)
            if estado["stage"] != "uploading" or request.headers.get("Upload-Offset") != str(estado["offset"]):
                abort(409, "Consulta el desplazamiento actual y reanuda la subida.")
            if not datos or estado["offset"] + len(datos) > estado["size"]:
                abort(400, "El fragmento excede el tamaño declarado.")
            with rutas.video.open("ab") as flujo:
                flujo.write(datos)
            return jsonify(offset=estado["offset"] + len(datos))

    @app.post("/jobs/<id>/submit")
    def enviar(id):
        propio(id)
        with cambios:
            estado = almacen.publico(id)
            if estado["stage"] == "uploading":
                if estado["offset"] != estado["size"]:
                    abort(409, "La subida está incompleta.")
                almacen.actualizar(id, stage="queued", mode="preparar", queued=time.time())
            return jsonify(almacen.publico(id))

    # ----- consulta -----------------------------------------------------------------
    @app.get("/jobs")
    def listar():
        token = propietario()
        with cambios:
            propios = [almacen.publico(i) for i in almacen.ids() if almacen.es_propietario(i, token)]
        return jsonify(sorted(propios, key=lambda e: e["updated"], reverse=True))

    @app.get("/jobs/<id>")
    def consultar(id):
        propio(id)
        return jsonify(almacen.publico(id))

    @app.get("/jobs/<id>/events")
    def eventos(id):
        rutas = propio(id)
        if not conexiones_sse.acquire(blocking=False):
            return "", 503
        inicial = request.headers.get("Last-Event-ID", "")

        def flujo():
            ultima = inicial
            while rutas.estado.exists():
                with cambios:
                    if not rutas.estado.exists():
                        return
                    estado = almacen.publico(id)
                if str(estado["revision"]) != ultima:
                    ultima = str(estado["revision"])
                    yield f"id: {ultima}\ndata: {json.dumps(estado)}\n\n"
                if estado["stage"] in ETAPAS_FINALES_SSE:
                    return
                with cambios:
                    cambios.wait(timeout=8)
                yield ": keepalive\n\n"

        respuesta = Response(flujo(), mimetype="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        respuesta.call_on_close(conexiones_sse.release)
        return respuesta

    # ----- vistas extraídas (avance de la captura) ---------------------------------
    @app.get("/jobs/<id>/frames")
    def fotogramas(id):
        """Vistas elegidas del video; tras calibrar dice cuáles tienen cámara y silueta."""
        rutas = propio(id)
        manifiesto = leer_json(rutas.manifiesto, {}) or {}
        calibrado = rutas.calibracion.is_file()
        return jsonify([
            {
                "name": f["name"],
                "seconds": round(f.get("seconds", 0), 2),
                "registered": (rutas.imagenes / f["name"]).is_file() if calibrado else None,
                "mask": (rutas.mascaras / f["name"]).is_file(),
            }
            for f in manifiesto.get("frames", [])
        ])

    @app.get("/jobs/<id>/frames/<nombre>")
    def miniatura(id, nombre):
        rutas = propio(id)
        if not NOMBRE_VISTA.fullmatch(nombre):
            abort(404)
        jpeg = _miniatura(rutas, nombre)
        if jpeg is None:
            abort(404)
        return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    # ----- revisión de máscaras y caja ----------------------------------------------
    @app.get("/jobs/<id>/views")
    def vistas(id):
        rutas = propio(id)
        if not rutas.vistas.is_file():
            abort(409)
        return jsonify(leer_json(rutas.vistas))

    @app.route("/jobs/<id>/views/<nombre>/<tipo>", methods=["GET", "PUT"])
    def vista(id, nombre, tipo):
        rutas = propio(id)
        if tipo not in {"mask", "image"} or not NOMBRE_VISTA.fullmatch(nombre):
            abort(404)
        mascara, imagen = rutas.mascaras / nombre, rutas.imagenes / nombre
        if not mascara.is_file() or not imagen.is_file():
            abort(404)
        if request.method == "GET":
            return send_file(mascara if tipo == "mask" else imagen, max_age=0)
        with cambios:
            if tipo != "mask" or almacen.leer(id)["stage"] != "review":
                abort(409)
            _reemplazar_mascara(mascara, request.get_data())
            return jsonify(saved=True)

    @app.route("/jobs/<id>/box", methods=["GET", "PUT"])
    def caja_reconstruccion(id):
        from nube import caja  # importa pycolmap solo cuando se usa

        rutas = propio(id)
        with cambios:
            if almacen.leer(id)["stage"] != "review":
                abort(409)
            if request.method == "GET":
                return jsonify(leer_json(rutas.caja_vista))
            datos = request.get_json(silent=True) or {}
            if not datos.get("auto") and not _caja_valida(datos):
                abort(400, "Centro o radio inválidos.")
            anterior = rutas.caja.read_text() if rutas.caja.exists() else None
            try:
                if datos.get("auto"):
                    rutas.caja.unlink(missing_ok=True)
                else:
                    guardar_json(rutas.caja, {"center": datos["center"], "radius": datos["radius"]})
                return jsonify(caja.caja_revision(rutas))
            except ValueError as exc:
                if anterior:
                    rutas.caja.write_text(anterior)
                else:
                    rutas.caja.unlink(missing_ok=True)
                abort(400, str(exc))

    @app.post("/jobs/<id>/continue")
    def continuar(id):
        rutas = propio(id)
        with cambios:
            estado = almacen.leer(id)
            if estado["stage"] == "review":
                mostrada = leer_json(rutas.caja_vista)
                if mostrada:  # se fija la caja que vio el usuario
                    guardar_json(rutas.caja, {"center": mostrada["center"], "radius": mostrada["radius"]})
                almacen.actualizar(id, stage="queued", mode="nube", queued=time.time(), error=None)
            elif estado.get("mode") not in {"nube", "ligero"} or estado["stage"] in {"failed", "recapture"}:
                abort(409)
            return jsonify(almacen.publico(id))

    @app.post("/jobs/<id>/retry")
    def reintentar(id):
        rutas = propio(id)
        with cambios:
            if almacen.leer(id)["stage"] != "failed":
                abort(409)
            preparado = rutas.vistas.exists()
            if preparado and not request.args.get("lean"):
                almacen.actualizar(id, stage="review", error=None)
            else:
                modo = "ligero" if preparado else "preparar"
                almacen.actualizar(id, stage="queued", mode=modo, queued=time.time(), error=None)
            return jsonify(almacen.publico(id))

    # ----- resultados ---------------------------------------------------------------
    @app.get("/jobs/<id>/artifacts/<nombre>")
    def artefacto(id, nombre):
        rutas = propio(id)
        estado = almacen.leer(id)
        permitidos = set(estado.get("published", []))
        if estado["stage"] == "done":
            permitidos |= ARTEFACTOS_FINALES
        intento = str(estado.get("attempt"))
        if nombre not in permitidos or request.args.get("attempt", intento) != intento:
            abort(404)
        ruta = rutas.intento(int(intento)) / nombre
        if not ruta.is_file():
            abort(404)
        return send_file(ruta, download_name=nombre, as_attachment=nombre.endswith((".ply", ".obj", ".xyz")), conditional=True)

    @app.delete("/jobs/<id>")
    def eliminar(id):
        propio(id)
        with cambios:
            if id in cola.ocupados:
                abort(409, "Espera a que termine la etapa en curso.")
            almacen.eliminar(id)
        return "", 204

    return app


def _miniatura(rutas, nombre: str, alto: int = 150) -> bytes | None:
    """JPEG pequeño de una vista. Si ya tiene silueta, el fondo se oscurece."""
    mascara_ruta, rectificada = rutas.mascaras / nombre, rutas.imagenes / nombre
    con_mascara = mascara_ruta.is_file() and rectificada.is_file()
    # La máscara está en la geometría rectificada: se usa esa imagen para que coincidan.
    imagen = cv2.imread(str(rectificada if con_mascara else rutas.fotogramas / nombre))
    if imagen is None:
        return None
    ancho = max(1, round(imagen.shape[1] * alto / imagen.shape[0]))
    imagen = cv2.resize(imagen, (ancho, alto), interpolation=cv2.INTER_AREA)
    if con_mascara:
        mascara = cv2.imread(str(mascara_ruta), cv2.IMREAD_GRAYSCALE)
        if mascara is not None:
            fondo = cv2.resize(mascara, (ancho, alto), interpolation=cv2.INTER_NEAREST) < 128
            imagen[fondo] = (imagen[fondo] * 0.25 + np.array([40, 30, 20]) * 0.75).astype(np.uint8)
    ok, datos = cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return datos.tobytes() if ok else None


def _caja_valida(datos: dict) -> bool:
    centro, radio = datos.get("center"), datos.get("radius")
    numero = lambda x: type(x) in (int, float) and math.isfinite(x)
    return (isinstance(centro, list) and len(centro) == 3 and all(map(numero, centro))
            and numero(radio) and radio > 1e-8)


def _reemplazar_mascara(ruta, png: bytes) -> None:
    """Valida el PNG recibido (mismas dimensiones) y lo guarda binarizado."""
    original = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)
    # Los bytes 16-24 de un PNG son el ancho y el alto (cabecera IHDR).
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", png[16:24]) != original.shape[::-1]:
        abort(400, "Las dimensiones no coinciden con la imagen.")
    corregida = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if corregida is None or corregida.shape != original.shape:
        abort(400, "Máscara PNG inválida.")
    temporal = ruta.with_suffix(".tmp.png")
    if not cv2.imwrite(str(temporal), ((corregida > 127) * 255).astype(np.uint8)):
        abort(500)
    temporal.replace(ruta)
