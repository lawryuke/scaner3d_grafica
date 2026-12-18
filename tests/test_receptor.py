"""Pruebas del servidor receptor: subida por fragmentos, reanudación y nombres."""

from nube.receptor import crear_app, nombre_libre

ID = "v15-1700000000-abc"


def test_subida_por_fragmentos_y_reanudacion(tmp_path):
    cliente = crear_app(tmp_path).test_client()
    contenido = b"0123456789abcde"
    assert cliente.get(f"/subidas/{ID}").get_json() == {"offset": 0, "completo": False}
    r = cliente.put(f"/subidas/{ID}?offset=0&total=15&nombre=mi video.MP4", data=contenido[:6])
    assert r.get_json() == {"offset": 6, "completo": False}
    assert not any(p.is_file() for p in tmp_path.iterdir())  # incompleto: no visible para el ejecutor

    # Un fragmento repetido (la respuesta se perdió) recibe la posición correcta.
    r = cliente.put(f"/subidas/{ID}?offset=0&total=15&nombre=mi video.MP4", data=contenido[:6])
    assert r.status_code == 409 and r.get_json()["offset"] == 6

    r = cliente.put(f"/subidas/{ID}?offset=6&total=15&nombre=mi video.MP4", data=contenido[6:])
    assert r.get_json() == {"offset": 15, "completo": True, "archivo": "mi_video.mp4"}
    assert (tmp_path / "mi_video.mp4").read_bytes() == contenido
    # Reintentar el último fragmento o consultar no crea otra copia.
    r = cliente.put(f"/subidas/{ID}?offset=6&total=15&nombre=mi video.MP4", data=contenido[6:])
    assert r.get_json()["completo"] and cliente.get(f"/subidas/{ID}").get_json()["completo"]
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["mi_video.mp4"]


def test_peticiones_invalidas(tmp_path):
    cliente = crear_app(tmp_path).test_client()
    assert cliente.get("/subidas/..%2Fx").status_code == 404
    assert cliente.put(f"/subidas/{ID}?offset=0&total=2", data=b"abc").status_code == 400
    assert cliente.put(f"/subidas/{ID}", data=b"abc").status_code == 400
    assert cliente.get("/").status_code == 200


def test_nombre_libre(tmp_path):
    assert nombre_libre(tmp_path, "../../etc/passwd").name == "passwd.mp4"
    (tmp_path / "toro.mov").touch()
    assert nombre_libre(tmp_path, "toro.MOV").name == "toro-2.mov"


def test_resultados_para_otro_equipo(tmp_path):
    resultados = tmp_path / "resultados"
    (resultados / "toro").mkdir(parents=True)
    (resultados / "toro" / "malla.obj").write_text("v 0 0 0\n")
    (resultados / "toro" / "secreto.txt").write_text("no")
    cliente = crear_app(tmp_path / "recibidos", resultados).test_client()
    assert cliente.get("/resultados").get_json() == {"resultados": [{"nombre": "toro", "archivos": ["malla.obj"]}]}
    assert cliente.get("/resultados/toro/malla.obj").data == b"v 0 0 0\n"
    assert cliente.get("/resultados/toro/secreto.txt").status_code == 404
    assert cliente.get("/resultados/toro/nube.xyz").status_code == 404
    assert cliente.get("/resultados/..%2Ftoro/malla.obj").status_code == 404
