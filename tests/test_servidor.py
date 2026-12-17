"""Pruebas de la API HTTP sin ejecutar el pipeline real.

La cola no se inicia: las pruebas cambian el estado a mano para simular las
etapas y comprobar subida, propiedad, revisión y descarga.
"""

import hashlib

import cv2
import numpy as np
import pytest

from nube.exportar import guardar_glb, guardar_ply
from nube.servidor.almacen import Almacen
from nube.servidor.app import crear_app
from nube.servidor.cola import Cola
from nube.trabajo import guardar_json

CABECERA = {"X-Capture": "1"}


@pytest.fixture
def entorno(tmp_path):
    almacen = Almacen(tmp_path / "datos")
    app = crear_app(almacen, Cola(almacen))
    return almacen, app.test_client()


def crear_trabajo(cliente, contenido=b"video de prueba"):
    r = cliente.post("/jobs", json={"size": len(contenido), "digest": hashlib.sha256(contenido).hexdigest()},
                     headers=CABECERA)
    assert r.status_code == 201
    return r.get_json()["id"]


def test_salud(entorno):
    _, cliente = entorno
    assert cliente.get("/health").get_json()["status"] == "ready"


def test_mutaciones_exigen_cabecera(entorno):
    _, cliente = entorno
    assert cliente.post("/jobs", json={}).status_code == 403


def test_subida_reanudable_y_envio(entorno):
    almacen, cliente = entorno
    contenido = b"0123456789"
    id = crear_trabajo(cliente, contenido)
    r = cliente.patch(f"/jobs/{id}/video", data=contenido[:4], headers={**CABECERA, "Upload-Offset": "0"})
    assert r.get_json()["offset"] == 4
    # Un desplazamiento incorrecto se rechaza para no mezclar fragmentos.
    assert cliente.patch(f"/jobs/{id}/video", data=b"x", headers={**CABECERA, "Upload-Offset": "0"}).status_code == 409
    assert cliente.post(f"/jobs/{id}/submit", headers=CABECERA).status_code == 409
    cliente.patch(f"/jobs/{id}/video", data=contenido[4:], headers={**CABECERA, "Upload-Offset": "4"})
    estado = cliente.post(f"/jobs/{id}/submit", headers=CABECERA).get_json()
    assert estado["stage"] == "queued" and estado["mode"] == "preparar"
    assert almacen.rutas(id).video.read_bytes() == contenido


def test_otro_navegador_no_ve_el_trabajo(entorno):
    almacen, cliente = entorno
    id = crear_trabajo(cliente)
    app = crear_app(almacen, Cola(almacen))
    with app.test_client() as ajeno:
        assert ajeno.get(f"/jobs/{id}").status_code == 404
        assert ajeno.get("/jobs").get_json() == []
    assert len(cliente.get("/jobs").get_json()) == 1


def test_revision_de_mascaras(entorno):
    almacen, cliente = entorno
    id = crear_trabajo(cliente)
    rutas = almacen.rutas(id)
    rutas.imagenes.mkdir(parents=True)
    rutas.mascaras.mkdir()
    cv2.imwrite(str(rutas.imagenes / "000001.png"), np.zeros((8, 10, 3), np.uint8))
    cv2.imwrite(str(rutas.mascaras / "000001.png"), np.zeros((8, 10), np.uint8))
    guardar_json(rutas.vistas, ["000001.png"])
    almacen.actualizar(id, stage="review")

    assert cliente.get(f"/jobs/{id}/views").get_json() == ["000001.png"]
    nueva = np.full((8, 10), 255, np.uint8)
    png = cv2.imencode(".png", nueva)[1].tobytes()
    assert cliente.put(f"/jobs/{id}/views/000001.png/mask", data=png, headers=CABECERA).status_code == 200
    assert cv2.imread(str(rutas.mascaras / "000001.png"), cv2.IMREAD_GRAYSCALE).min() == 255
    # Otro tamaño se rechaza.
    otra = cv2.imencode(".png", np.zeros((4, 4), np.uint8))[1].tobytes()
    assert cliente.put(f"/jobs/{id}/views/000001.png/mask", data=otra, headers=CABECERA).status_code == 400

    estado = cliente.post(f"/jobs/{id}/continue", headers=CABECERA).get_json()
    assert estado["stage"] == "queued" and estado["mode"] == "nube"


def test_descarga_de_resultados(entorno):
    almacen, cliente = entorno
    id = crear_trabajo(cliente)
    carpeta = almacen.rutas(id).intento(1)
    carpeta.mkdir(parents=True)
    xyz = np.random.default_rng(0).random((10, 3), dtype=np.float32)
    rgb = np.zeros((10, 3), np.uint8)
    guardar_ply(carpeta / "nube.ply", xyz, rgb)
    guardar_glb(carpeta / "nube.glb", xyz, rgb)
    caras = np.array([[0, 1, 2]], np.int32)
    guardar_ply(carpeta / "malla.ply", xyz, rgb, caras)
    guardar_glb(carpeta / "malla.glb", xyz, rgb, caras=caras)
    almacen.actualizar(id, stage="reconstructing", attempt=1)
    assert cliente.get(f"/jobs/{id}/artifacts/nube.ply").status_code == 404  # aún no publicado
    almacen.actualizar(id, stage="done", preview="nube.glb", points=10)
    r = cliente.get(f"/jobs/{id}/artifacts/nube.glb?attempt=1")
    assert r.status_code == 200 and r.data[:4] == b"glTF"
    assert cliente.get(f"/jobs/{id}/artifacts/nube.glb?attempt=2").status_code == 404
    assert cliente.get(f"/jobs/{id}/artifacts/malla.ply?attempt=1").status_code == 200
    assert cliente.get(f"/jobs/{id}/artifacts/otro.ply?attempt=1").status_code == 404
    assert cliente.delete(f"/jobs/{id}", headers=CABECERA).status_code == 204
    assert not almacen.existe(id)


def test_eventos_sse(entorno):
    almacen, cliente = entorno
    id = crear_trabajo(cliente)
    almacen.actualizar(id, stage="done", attempt=1)
    cuerpo = cliente.get(f"/jobs/{id}/events").get_data(as_text=True)
    assert cuerpo.startswith("id: ") and '"stage": "done"' in cuerpo


def test_vistas_extraidas_con_camara_y_silueta(entorno):
    almacen, cliente = entorno
    id = crear_trabajo(cliente)
    rutas = almacen.rutas(id)
    rutas.fotogramas.mkdir()
    for nombre in ("000001.png", "000003.png"):
        cv2.imwrite(str(rutas.fotogramas / nombre), np.full((40, 60, 3), 200, np.uint8))
    guardar_json(rutas.manifiesto, {"frames": [{"name": "000001.png", "seconds": 0.0},
                                               {"name": "000003.png", "seconds": 0.5}]})
    lista = cliente.get(f"/jobs/{id}/frames").get_json()
    assert [f["registered"] for f in lista] == [None, None]  # aún sin calibrar

    # Tras calibrar solo la primera tiene imagen rectificada y silueta.
    rutas.imagenes.mkdir(parents=True)
    rutas.mascaras.mkdir()
    cv2.imwrite(str(rutas.imagenes / "000001.png"), np.full((40, 60, 3), 200, np.uint8))
    mascara = np.zeros((40, 60), np.uint8)
    mascara[10:30, 20:40] = 255
    cv2.imwrite(str(rutas.mascaras / "000001.png"), mascara)
    guardar_json(rutas.calibracion, {"registered": 1, "selected": 2, "reprojection_px": 0.5})
    lista = cliente.get(f"/jobs/{id}/frames").get_json()
    assert [(f["registered"], f["mask"]) for f in lista] == [(True, True), (False, False)]

    r = cliente.get(f"/jobs/{id}/frames/000001.png")
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    miniatura = cv2.imdecode(np.frombuffer(r.data, np.uint8), cv2.IMREAD_COLOR)
    alto, ancho = miniatura.shape[:2]
    assert miniatura[alto // 2, ancho // 2].mean() > miniatura[2, 2].mean() + 80  # fondo oscurecido
    assert cliente.get(f"/jobs/{id}/frames/..%2Festado.json").status_code == 404


def test_cola_publica_registro_y_etapa_del_fallo(entorno, monkeypatch):
    import subprocess
    import sys

    almacen, _ = entorno
    id = almacen.crear("a" * 64, 1, "b" * 64)
    almacen.actualizar(id, stage="starting", mode="nube", attempt=1)
    guion = (
        "import json\n"
        "print('NUBE ' + json.dumps({'stage': 'reconstructing', 'progress': 10, 'detail': 'Mapa 1 de 9'}))\n"
        "print('linea de COLMAP')\n"
        "print('NUBE ' + json.dumps({'stage': 'meshing'}))\n"
        "raise SystemExit('fallo simulado')\n"
    )
    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen",
                        lambda _args, **kw: popen([sys.executable, "-u", "-c", guion], **kw))
    Cola(almacen)._ejecutar(id, "nube")
    estado = almacen.leer(id)
    assert estado["stage"] == "failed" and estado["failedStage"] == "meshing"
    assert estado["detail"] is None and estado["progress"] is None  # no arrastra los de la etapa anterior
    assert estado["log"] == ["▸ Mapa 1 de 9", "linea de COLMAP", "fallo simulado"]
