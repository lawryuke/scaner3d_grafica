"""Pruebas de escritura PLY/GLB y de la geometría de cámaras."""

import json
import struct

import numpy as np
from escena_sintetica import camara_en

from nube.exportar import guardar_glb, guardar_obj, guardar_ply, guardar_xyz, leer_ply, orientacion_vertical
from nube.geometria import elegir_vecinas, rango_profundidad


def test_ply_ida_y_vuelta(tmp_path):
    xyz = np.random.default_rng(0).random((50, 3), dtype=np.float32)
    rgb = np.random.default_rng(1).integers(0, 255, (50, 3), dtype=np.uint8)
    guardar_ply(tmp_path / "n.ply", xyz, rgb)
    leido_xyz, leido_rgb, caras = leer_ply(tmp_path / "n.ply")
    assert np.array_equal(xyz, leido_xyz) and np.array_equal(rgb, leido_rgb) and len(caras) == 0


def test_ply_malla(tmp_path):
    xyz = np.eye(3, dtype=np.float32)
    caras = np.array([[0, 1, 2]], np.int32)
    T = np.arange(16.0).reshape(4, 4)
    guardar_ply(tmp_path / "m.ply", xyz, np.zeros((3, 3), np.uint8), caras, T)
    leido, _, leidas = leer_ply(tmp_path / "m.ply")
    assert np.array_equal(leidas, caras) and np.array_equal(leido, xyz)
    assert b"comment nube_orientacion 0 1 2 3 4" in (tmp_path / "m.ply").read_bytes()


def test_glb_malla(tmp_path):
    xyz = np.eye(3, dtype=np.float32)
    guardar_glb(tmp_path / "m.glb", xyz, np.zeros((3, 3), np.uint8), caras=np.array([[0, 1, 2]]),
                normales=np.tile([0.0, 0, 1], (3, 1)))
    datos = (tmp_path / "m.glb").read_bytes()
    gltf = json.loads(datos[20:20 + struct.unpack("<I", datos[12:16])[0]])
    primitiva = gltf["meshes"][0]["primitives"][0]
    assert primitiva["mode"] == 4 and set(primitiva["attributes"]) == {"POSITION", "COLOR_0", "NORMAL"}
    assert gltf["accessors"][primitiva["indices"]]["count"] == 3
    assert all(v["byteOffset"] % 4 == 0 for v in gltf["bufferViews"])


def test_glb_valido(tmp_path):
    xyz = np.random.default_rng(0).random((7, 3), dtype=np.float32)
    guardar_glb(tmp_path / "n.glb", xyz, np.zeros((7, 3), np.uint8), np.eye(4))
    datos = (tmp_path / "n.glb").read_bytes()
    magia, version, longitud = struct.unpack("<4sII", datos[:12])
    assert magia == b"glTF" and version == 2 and longitud == len(datos)
    largo_json = struct.unpack("<I", datos[12:16])[0]
    gltf = json.loads(datos[20:20 + largo_json])
    assert gltf["meshes"][0]["primitives"][0]["mode"] == 0  # puntos
    assert gltf["accessors"][0]["count"] == 7
    assert len(datos) % 4 == 0


def test_glb_vacio(tmp_path):
    guardar_glb(tmp_path / "v.glb", np.zeros((0, 3)), np.zeros((0, 3)))
    assert (tmp_path / "v.glb").read_bytes()[:4] == b"glTF"


def test_orientacion_vertical():
    # Cámaras estándar: el eje y de imagen apunta abajo, así que "arriba" es -y del mundo.
    T = orientacion_vertical([np.eye(3)], np.zeros(3))
    assert np.allclose(T[:3, :3] @ np.array([0, -1.0, 0]), [0, 1, 0])


def test_rango_y_vecinas():
    cams = [camara_en(x, 0) for x in (0, 0.5, 1.0, 5.0)]
    cercano, lejano = rango_profundidad(cams[0], np.array([0, 0, 2.0]), 0.5)
    assert 0 < cercano < 2 < lejano
    vecinas = elegir_vecinas(cams, np.array([0, 0, 2.0]), 2)
    assert vecinas[0] == [1, 2]  # la cámara a x=5 forma un ángulo demasiado grande


def test_xyz_solo_puntos_orientados(tmp_path):
    xyz = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    T = np.eye(4)
    T[:3, 3] = [-1, -2, -3]
    guardar_xyz(tmp_path / "n.xyz", xyz, T)
    leido = np.loadtxt(tmp_path / "n.xyz")
    assert leido.shape == (2, 3) and np.allclose(leido, xyz - [1, 2, 3])


def test_obj_vertices_colores_y_caras(tmp_path):
    xyz = np.eye(3, dtype=np.float32)
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    guardar_obj(tmp_path / "m.obj", xyz, rgb, np.array([[0, 1, 2]]))
    lineas = (tmp_path / "m.obj").read_text().splitlines()
    vertices = np.array([l.split()[1:] for l in lineas if l.startswith("v ")], float)
    caras = [l.split()[1:] for l in lineas if l.startswith("f ")]
    assert np.allclose(vertices[:, :3], xyz) and np.allclose(vertices[:, 3:], rgb / 255)
    assert caras == [["1", "2", "3"]]  # OBJ cuenta los vértices desde 1
