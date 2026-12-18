"""Escritura de nubes de puntos y mallas en PLY, GLB, OBJ y XYZ.

* PLY binario: formato estándar para MeshLab, CloudCompare, Blender, Open3D, etc.
* GLB (glTF 2.0 binario) con primitiva de puntos o de triángulos: lo abre el
  visor web (Three.js), Blender y cualquier visor glTF.
* OBJ (texto): vértices y conectividad de la malla (triángulos).
* XYZ (texto): solo los puntos, sin conectividad.

Todos se escriben sin dependencias externas.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def _validar(xyz: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.ascontiguousarray(xyz, np.float32).reshape(-1, 3)
    rgb = np.ascontiguousarray(rgb, np.uint8).reshape(-1, 3)
    if len(xyz) != len(rgb):
        raise ValueError("xyz y rgb deben tener la misma cantidad de puntos.")
    return xyz, rgb


def _escribir_atomico(ruta: Path, datos: bytes) -> None:
    temporal = ruta.with_name(ruta.name + ".tmp")
    temporal.write_bytes(datos)
    temporal.replace(ruta)


_VERTICE = np.dtype([("p", "<f4", 3), ("c", "u1", 3)])
_CARA = np.dtype([("n", "u1"), ("i", "<i4", 3)])  # lista de 3 índices por triángulo


# Comentario de la cabecera PLY con la matriz 4x4 (por filas) que orienta el modelo.
COMENTARIO_ORIENTACION = "nube_orientacion"


def guardar_ply(ruta: Path, xyz: np.ndarray, rgb: np.ndarray, caras: np.ndarray | None = None,
                transformacion: np.ndarray | None = None) -> None:
    """Guarda una nube (o una malla, si se pasan ``caras``) como PLY binario.

    Vértices: x, y, z (float) y red, green, blue (uchar).
    Caras: lista de 3 índices (int) por triángulo.
    ``transformacion`` (4x4) no cambia las coordenadas: se anota como comentario
    ``nube_orientacion`` para que un visor (p. ej. visor/visor.cpp) muestre el
    modelo centrado y con la vertical hacia arriba. Otros programas lo ignoran.
    """
    xyz, rgb = _validar(xyz, rgb)
    caras = np.zeros((0, 3), np.int32) if caras is None else np.asarray(caras, np.int32).reshape(-1, 3)
    comentario = ""
    if transformacion is not None:
        valores = " ".join(f"{x:.9g}" for x in np.asarray(transformacion, np.float64).reshape(-1))
        comentario = f"comment {COMENTARIO_ORIENTACION} {valores}\n"
    cabecera = (
        "ply\nformat binary_little_endian 1.0\n" + comentario
        + f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        + (f"element face {len(caras)}\nproperty list uchar int vertex_indices\n" if len(caras) else "")
        + "end_header\n"
    ).encode()
    vertices = np.empty(len(xyz), _VERTICE)
    vertices["p"], vertices["c"] = xyz, rgb
    triangulos = np.empty(len(caras), _CARA)
    triangulos["n"], triangulos["i"] = 3, caras
    _escribir_atomico(ruta, cabecera + vertices.tobytes() + triangulos.tobytes())


def leer_ply(ruta: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lee un PLY escrito por ``guardar_ply``. Devuelve (xyz, rgb, caras)."""
    datos = ruta.read_bytes()
    fin = datos.index(b"end_header\n") + len(b"end_header\n")
    cabecera = datos[:fin].decode()

    def cantidad(elemento: str) -> int:
        marca = f"element {elemento} "
        return int(cabecera.split(marca)[1].split("\n")[0]) if marca in cabecera else 0

    nv, nf = cantidad("vertex"), cantidad("face")
    vertices = np.frombuffer(datos, _VERTICE, count=nv, offset=fin)
    caras = np.frombuffer(datos, _CARA, count=nf, offset=fin + nv * _VERTICE.itemsize)
    return vertices["p"].copy(), vertices["c"].copy(), caras["i"].astype(np.int32)


def _aplicar(xyz: np.ndarray, transformacion: np.ndarray | None) -> np.ndarray:
    """Coordenadas transformadas por una matriz 4x4 (o sin cambios si no hay)."""
    if transformacion is None:
        return xyz
    T = np.asarray(transformacion, np.float64)
    return (xyz @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def _lineas(formato: str, valores: np.ndarray) -> str:
    """Formatea cada fila de ``valores`` con ``formato`` (mucho más rápido que savetxt)."""
    if len(valores) == 0:
        return ""
    return (formato * len(valores)) % tuple(valores.reshape(-1).tolist())


def guardar_xyz(ruta: Path, xyz: np.ndarray, transformacion: np.ndarray | None = None) -> None:
    """Guarda solo los puntos, sin conectividad: una línea ``x y z`` por punto.

    ``transformacion`` (4x4) se aplica a las coordenadas, porque el formato XYZ no
    tiene dónde anotarla: así el objeto queda centrado y con la vertical en +Y.
    """
    xyz = _aplicar(np.ascontiguousarray(xyz, np.float32).reshape(-1, 3), transformacion)
    _escribir_atomico(ruta, _lineas("%.6f %.6f %.6f\n", xyz).encode())


def guardar_obj(ruta: Path, xyz: np.ndarray, rgb: np.ndarray, caras: np.ndarray,
                transformacion: np.ndarray | None = None) -> None:
    """Guarda una malla como OBJ de texto: vértices (``v``) y triángulos (``f``).

    Cada vértice lleva su color como ``v x y z r g b`` (r, g, b entre 0 y 1),
    extensión que leen MeshLab, Blender, CloudCompare y visor/visor.cpp; los
    programas que no la conocen ignoran los tres últimos números. Los índices de
    ``f`` empiezan en 1. ``transformacion`` se aplica como en ``guardar_xyz``.
    """
    xyz, rgb = _validar(xyz, rgb)
    xyz = _aplicar(xyz, transformacion)
    caras = np.asarray(caras, np.int64).reshape(-1, 3)
    vertices = np.concatenate([xyz.astype(np.float64), rgb / 255.0], axis=1)
    texto = (f"# nube_puntos: {len(xyz)} vértices, {len(caras)} triángulos\n"
             + _lineas("v %.6f %.6f %.6f %.4f %.4f %.4f\n", vertices)
             + _lineas("f %d %d %d\n", caras + 1))
    _escribir_atomico(ruta, texto.encode())


def _relleno(datos: bytes, byte: bytes) -> bytes:
    """glTF exige que cada bloque mida un múltiplo de 4 bytes."""
    return datos + byte * (-len(datos) % 4)


class _ConstructorGlb:
    """Arma el búfer binario y los accesores de un archivo glTF."""

    def __init__(self):
        self.binario = bytearray()
        self.vistas: list[dict] = []
        self.accesores: list[dict] = []

    def agregar(self, datos: np.ndarray, tipo: str, componente: int, destino: int, **extra) -> int:
        """Añade un arreglo y devuelve el índice de su accesor."""
        self.binario += b"\0" * (-len(self.binario) % 4)  # alineación a 4 bytes
        bloque = np.ascontiguousarray(datos).tobytes()
        self.vistas.append({"buffer": 0, "byteOffset": len(self.binario), "byteLength": len(bloque),
                            "target": destino})
        self.binario += bloque
        self.accesores.append({"bufferView": len(self.vistas) - 1, "componentType": componente,
                               "count": len(datos), "type": tipo, **extra})
        return len(self.accesores) - 1


def guardar_glb(ruta: Path, xyz: np.ndarray, rgb: np.ndarray, transformacion: np.ndarray | None = None,
                caras: np.ndarray | None = None, normales: np.ndarray | None = None) -> None:
    """Guarda una nube (primitiva de puntos) o una malla (si hay ``caras``) como GLB.

    ``transformacion`` (4x4) se guarda en el nodo; sirve para orientar el modelo
    con el eje vertical hacia arriba sin alterar las coordenadas originales.
    """
    xyz, rgb = _validar(xyz, rgb)
    n = len(xyz)
    es_malla = caras is not None and len(caras) > 0
    gltf: dict = {"asset": {"version": "2.0", "generator": "nube_puntos"}, "scene": 0}
    if n == 0:
        # glTF no admite bloques vacíos: se publica una escena sin geometría.
        gltf["scenes"] = [{"nodes": []}]
        binario = b""
    else:
        glb = _ConstructorGlb()
        atributos = {
            "POSITION": glb.agregar(xyz, "VEC3", 5126, 34962, min=xyz.min(0).tolist(), max=xyz.max(0).tolist()),
            # COLOR_0 como RGBA uint8 normalizado (4 bytes por vértice, alineado).
            "COLOR_0": glb.agregar(np.concatenate([rgb, np.full((n, 1), 255, np.uint8)], axis=1),
                                   "VEC4", 5121, 34962, normalized=True),
        }
        primitiva: dict = {"attributes": atributos, "mode": 0}
        if es_malla:
            if normales is not None:
                atributos["NORMAL"] = glb.agregar(np.asarray(normales, np.float32), "VEC3", 5126, 34962)
            indices = np.asarray(caras, np.uint32).reshape(-1)
            primitiva.update(mode=4, material=0, indices=glb.agregar(indices, "SCALAR", 5125, 34963))
            gltf["materials"] = [{
                "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0.0,
                                         "roughnessFactor": 0.9},
                "doubleSided": True,  # la malla puede quedar abierta por debajo
            }]
        nodo: dict = {"mesh": 0, "name": "malla" if es_malla else "nube"}
        if transformacion is not None:
            nodo["matrix"] = np.asarray(transformacion, np.float64).T.reshape(-1).tolist()  # orden por columnas
        gltf.update(
            scenes=[{"nodes": [0]}], nodes=[nodo], meshes=[{"primitives": [primitiva]}],
            buffers=[{"byteLength": len(glb.binario)}], bufferViews=glb.vistas, accessors=glb.accesores,
        )
        binario = bytes(glb.binario)

    bloque_json = _relleno(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    bloques = struct.pack("<I4s", len(bloque_json), b"JSON") + bloque_json
    if binario:
        bloque_bin = _relleno(binario, b"\0")
        bloques += struct.pack("<I4s", len(bloque_bin), b"BIN\0") + bloque_bin
    _escribir_atomico(ruta, struct.pack("<4sII", b"glTF", 2, 12 + len(bloques)) + bloques)


def orientacion_vertical(R_camaras: list[np.ndarray], centro: np.ndarray) -> np.ndarray:
    """Matriz 4x4 que centra la nube y pone hacia arriba (+Y) la vertical de las cámaras.

    En una cámara, el eje y de la imagen apunta hacia abajo, así que la vertical
    del mundo se estima como el promedio de -R[1] de todas las vistas.
    """
    arriba = -np.mean([R[1] for R in R_camaras], axis=0)
    arriba /= max(np.linalg.norm(arriba), 1e-12)
    # Base ortonormal con 'arriba' como eje Y.
    auxiliar = np.array([1.0, 0, 0]) if abs(arriba[0]) < 0.9 else np.array([0, 0, 1.0])
    x = np.cross(arriba, auxiliar)
    x /= np.linalg.norm(x)
    z = np.cross(x, arriba)
    rotacion = np.stack([x, arriba, z])  # filas: nuevos ejes expresados en el mundo
    T = np.eye(4)
    T[:3, :3] = rotacion
    T[:3, 3] = -rotacion @ centro
    return T
