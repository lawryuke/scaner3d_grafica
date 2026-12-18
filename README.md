# Nube de puntos y malla a partir de video

Graba un video alrededor de un objeto (o súbelo desde el PC) y obtén una **nube de puntos densa** y una **malla triangular**, ambas con color, que puedes girar en el navegador y descargar en PLY o GLB. Cada resultado se guarda también como **`malla.obj`** (vértices + triángulos) y **`nube.xyz`** (solo puntos, sin conectividad).

- **Python**: extracción de fotogramas, calibración de cámaras (COLMAP), máscaras, orquestación y API HTTP.
- **C++ / CUDA**: el procesamiento pesado (estéreo multivista, filtrado, submuestreo, fusión TSDF y extracción de la malla) en `nucleo/`, con una versión CPU equivalente.
- **Cliente web**: copiado de la parte *client* de ProbeSDF (`capture/web`) y adaptado a nubes de puntos y mallas (`cliente/`).

## Demostración: panetón

| Nube densa | Nube densa (vista superior) | Malla con color |
|---|---|---|
| ![Panetón: nube densa de frente](docs/img/paneton_nube.jpg) | ![Panetón: nube densa vista desde arriba](docs/img/paneton_nube_arriba.jpg) | ![Panetón: malla triangular con color](docs/img/paneton_malla.jpg) |

*Resultados de `paneton.mp4` vistos en el visor 3D (`visor/`): la nube `nube.ply` de frente y desde arriba, y la malla `malla.ply`. Se distinguen la cúpula dorada y el papel del molde con su rombo y sus lunares. Los huecos de la malla quedan en el papel oscuro, donde hubo menos profundidad medida.*

## Ejemplo: torito de cerámica

![Torito: foto, nube densa, malla y malla con color desde la misma cámara](docs/img/torito.jpg)

*Video de teléfono de 24 s a 1080p, sin revisar las máscaras. En cada fila: un fotograma y la nube y la malla vistas desde la misma cámara calibrada. Las letras sueltas alrededor del toro son el papel de la mesa, que la máscara automática no separó del objeto. Los huecos aparecen donde ninguna cámara midió profundidad, como las zonas blancas sin textura.*

| Etapa | Resultado | Tiempo |
|---|---|---|
| Vistas | 47 fotogramas nítidos de 24 s de video | ~5 s |
| Calibración (COLMAP) | 47 de 47 cámaras registradas, error de reproyección 0,56 px | ~45 s |
| Máscaras (GrabCut) | 47 máscaras automáticas | ~15 s |
| Nube densa (CUDA) | 398 330 puntos | 6,7 s |
| Malla (CUDA) | 155 378 triángulos | 0,2 s |

Medido con una RTX 4060. Para repetirlo con tu propio video:

```bash
mkdir -p ejemplo/mi_objeto && cp mi_video.mp4 ejemplo/mi_objeto/video
.venv/bin/python -m nube.pipeline ejemplo/mi_objeto preparar
.venv/bin/python -m nube.pipeline ejemplo/mi_objeto nube
.venv/bin/python scripts/figura_readme.py ejemplo/mi_objeto figura.jpg --vistas 0 20 35
```

La carpeta `ejemplo/` no se sube a git (videos y resultados pesan decenas de MB).

## Cómo funciona

```
video ──► fotogramas nítidos ──► COLMAP (poses + nube dispersa) ──► máscaras (GrabCut)
      ──► revisión del usuario ──► mapas de profundidad (CUDA) ──┬► filtro estricto ──► nube.ply / nube.glb
                                                                  └► filtro amplio ──► TSDF + Surface Nets (CUDA) ──► malla.ply / malla.glb
```

| Etapa | Archivo | Qué hace |
|---|---|---|
| 1. Vistas | `src/nube/video.py` | FFmpeg decodifica 4 fps; se conserva la vista más nítida de cada par (varianza del laplaciano) y se descartan las repetidas. |
| 2. Cámaras | `src/nube/calibracion.py` | COLMAP estima la pose de cada vista y rectifica las imágenes (sin distorsión). |
| 3. Máscaras | `src/nube/mascaras.py` | GrabCut separa el objeto del fondo; el usuario puede corregirlas en el navegador. |
| 4. Caja | `src/nube/caja.py` | Cubo que contiene al objeto; limita las profundidades buscadas y recorta la nube. |
| 5. Profundidad | `nucleo/` (`barrido_planos`) | **Plane sweep**: para cada píxel se prueban 128 profundidades y se elige la de mayor correlación ZNCC con 4 vistas vecinas. Un hilo CUDA por píxel. |
| 6. Fusión | `nucleo/` (`filtro_consistencia`, `retroproyectar`) | Un píxel se acepta si al menos 2 vistas vecinas confirman su profundidad; luego se convierte en punto 3D con color. |
| 7. Limpieza | `nucleo/` (`submuestreo_voxel`) + `densificacion.py` | Un punto por vóxel (ordenar y reducir por clave con Thrust) y eliminación de puntos aislados. |
| 8. Fusión TSDF | `nucleo/` (`integrar_tsdf`) | La caja se divide en 256³ vóxeles. Cada vóxel promedia su distancia con signo a la superficie vista desde todas las cámaras (positiva delante, negativa detrás, truncada a 4 vóxeles) y el color. Un hilo CUDA por vóxel. |
| 9. Malla | `nucleo/` (`extraer_superficie`) + `mallado.py` | **Surface Nets**: un vértice en cada celda donde la TSDF cambia de signo y un cuadrilátero por cada arista cruzada. Es la variante dual de Marching Cubes: sin tablas de casos, con mallas cerradas y orientadas. Después se quitan las piezas sueltas y se calculan las normales. |

La malla usa los mismos mapas que la nube, pero con un filtro de consistencia más amplio: la TSDF promedia el ruido, pero necesita mapas casi completos. Con el filtro estricto de la nube solo quedaba ~25 % de los píxeles y la malla salía llena de huecos.

## Estructura

```
nube_puntos/
├── CMakeLists.txt, pyproject.toml   compilación (scikit-build-core + pybind11)
├── nucleo/                          C++ y CUDA
│   ├── include/nube/comun.hpp       matemática compartida CPU/GPU (proyección, ZNCC, ...)
│   ├── include/nube/algoritmos.hpp  interfaz: nube::cpu y nube::cuda
│   ├── src/cpu/algoritmos_cpu.cpp   estéreo y nube en C++ (OpenMP)
│   ├── src/cpu/malla_cpu.cpp        TSDF y Surface Nets en C++
│   ├── src/cuda/algoritmos_cuda.cu  kernels CUDA del estéreo y la nube
│   ├── src/cuda/malla_cuda.cu       kernels CUDA de la TSDF y la malla
│   ├── src/cuda/memoria.cuh         búfer de GPU con RAII y control de errores
│   └── src/enlaces.cpp              módulo de Python nube._nucleo
├── src/nube/                        Python
│   ├── pipeline.py                  orquesta las etapas (CLI)
│   ├── receptor.py, receptor.html   servidor que solo recibe videos del celular
│   ├── ejecutor.py                  procesa los videos recibidos e imprime cada paso
│   ├── nucleo.py                    elige CUDA o CPU
│   ├── densificacion.py             mapas de profundidad, filtrado y nube
│   ├── mallado.py                   malla: TSDF, limpieza y normales
│   ├── geometria.py, config.py, trabajo.py, eventos.py, exportar.py, ...
│   └── servidor/                    API HTTP (Flask): almacen.py, cola.py, app.py
├── cliente/                         cliente web React (de ProbeSDF)
├── scripts/                         compilar, iniciar, procesar.sh y figura del README
├── visor/                           visor OpenGL de escritorio (GLUT)
├── docs/API.md                      referencia de la API
└── tests/                           pruebas (pytest)
```

La matemática por píxel está en `comun.hpp` y se compila para CPU y GPU (`__host__ __device__`). Así ambas versiones calculan lo mismo y las pruebas comparan sus resultados.

## Requisitos

| | Probado con |
|---|---|
| Linux, Python 3.11 y [uv](https://docs.astral.sh/uv/) | Ubuntu, Python 3.11.18 |
| CMake ≥ 3.20, g++ con OpenMP | CMake 4.2 |
| FFmpeg (`ffmpeg`, `ffprobe`) | |
| *Opcional*: GPU NVIDIA + CUDA Toolkit (nvcc) y un g++ compatible | RTX 4060, CUDA 13.5, g++-13 |
| Node 22.12 o posterior (cliente) | |

Sin GPU todo funciona con la versión CPU, solo que más lento.

## Instalación

```bash
cd nube_puntos
./scripts/compilar.sh            # crea .venv y compila el núcleo (con CUDA si hay nvcc)
npm --prefix cliente ci
npm --prefix cliente run build
```

`compilar.sh` usa `g++-13` como compilador de apoyo de nvcc si está instalado (nvcc no acepta g++ 15). Para otro compilador: `CUDAHOSTCXX=/ruta/g++ ./scripts/compilar.sh`. Para compilar solo CPU: `NUBE_CUDA=0 ./scripts/compilar.sh`.

La arquitectura CUDA se detecta sola (`native`). Para compilar para otra GPU: `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=86` en el `uv pip install` del script.

## Uso

### Celular → PC: receptor y ejecutor (lo más simple)

El celular solo envía el video y todo el procesamiento ocurre en el PC, con el avance a la vista en su terminal. Son dos programas:

```bash
./scripts/iniciar-receptor.sh    # terminal 1: servidor que recibe videos (puerto 8090) y los guarda en recibidos/
./scripts/iniciar-ejecutor.sh    # terminal 2: procesa cada video de recibidos/ e imprime cada paso
```

1. El receptor imprime la dirección que debes abrir en el celular, por ejemplo `http://192.168.1.20:8090`. El celular debe estar en la misma Wi-Fi que el PC, o en la misma red de Tailscale.
2. En el celular, pulsa **Grabar video** o **Elegir video de la galería**. El video se envía en fragmentos y, si se corta la red, la subida continúa sola desde donde quedó.
3. En la terminal del ejecutor verás cada etapa (fotogramas, cámaras, máscaras, nube, malla) y al final la carpeta con los archivos y el comando para verlos.

Las máscaras automáticas se aceptan sin revisión. El ejecutor también procesa videos sueltos sin el receptor: `./scripts/iniciar-ejecutor.sh mi_video.mp4`. Añade `--ligero` para una resolución menor, más rápida en un PC sin GPU.

Cada video queda en su propia carpeta, **`resultados/<nombre-del-video>/`**:

| Archivo | Contenido |
|---|---|
| `malla.obj` | Malla: vértices (`v x y z r g b`) + triángulos (`f i j k`), en texto |
| `nube.xyz` | Nube densa: una línea `x y z` por punto, sin conectividad |
| `malla.ply`, `malla.glb` | La misma malla, en binario |
| `nube.ply`, `nube.glb` | La misma nube con color, en binario |
| `proceso/` | Intermedios (video, fotogramas, COLMAP, máscaras) y `registro.log` |
| `ERROR.txt` | Solo si el proceso falló: el motivo |

En OBJ y XYZ las coordenadas ya vienen centradas en el objeto y con la vertical en +Y.

#### Ver los resultados desde otro equipo por Tailscale

El receptor también entrega los archivos terminados. En el otro equipo (por ejemplo la laptop), con este repositorio clonado y el visor compilado (`make -C visor`):

```bash
./scripts/ver.sh <IP-TAILSCALE-PC>                 # lista los videos procesados en el PC
./scripts/ver.sh <IP-TAILSCALE-PC> torito          # descarga malla.obj y la abre en el visor
./scripts/ver.sh <IP-TAILSCALE-PC> torito nube     # descarga nube.xyz y la abre
```

La IP de Tailscale del PC se ve con `tailscale ip -4` (empieza por `100.`), y el receptor la imprime al arrancar. Los archivos quedan en `descargas/<nombre>/` de la laptop. Para que el receptor escuche solo en Tailscale y no en la Wi-Fi: `NUBE_RECEPTOR_HOST=$(tailscale ip -4) ./scripts/iniciar-receptor.sh`. En ese caso, el celular también debe usar Tailscale.

En el mismo PC se abren directamente:

```bash
./visor/visor resultados/torito/malla.obj    # malla con color (F sólido, W alambre, P puntos)
./visor/visor resultados/torito/nube.xyz     # nube de puntos
```

También los abren MeshLab, Blender (*Archivo → Importar → Wavefront (.obj)*) y CloudCompare.

### Con el navegador (cliente React, con revisión de máscaras)

```bash
./scripts/iniciar-servidor.sh    # terminal 1: API en http://127.0.0.1:8080
./scripts/iniciar-cliente.sh     # terminal 2: abre http://localhost:5173
```

1. **Grabar con la cámara** o **Importar video**: una vuelta lenta alrededor de un objeto inmóvil, con buena luz.
2. **Procesar video**: se sube por fragmentos (reanudable) y se calibran las cámaras.
3. **Revisión de siluetas**: pinta en verde lo que pertenece al objeto; ajusta la caja amarilla si hace falta.
4. **Confirmar y reconstruir**: primero aparece la nube dispersa de COLMAP, luego la nube densa y al final la malla.
5. Alterna entre **Ver malla** y **Ver nube de puntos**, y descarga `malla.ply`, `malla.glb`, `nube.ply` o `nube.glb` (MeshLab, CloudCompare, Blender, Open3D).

Para usar el celular en la misma red Wi-Fi, inicia el cliente con `NUBE_CLIENTE_HOST=0.0.0.0 ./scripts/iniciar-cliente.sh` y abre `http://<IP-del-PC>:5173` en el teléfono. La API puede seguir escuchando solo en `127.0.0.1`, porque el cliente le reenvía las peticiones. Si la API corre en otro equipo: `NUBE_API_URL=http://<ip>:8080 ./scripts/iniciar-cliente.sh`.

#### PC con GPU y laptop por Tailscale (celular en la red de la laptop)

No hay límite de duración, tamaño ni resolución, y el video puede grabarse vertical u horizontal (incluso girando el teléfono a mitad de la toma). En videos largos se decodifican menos fotogramas por segundo, hasta un máximo de 600 (`candidatos_max` en `config.py`). El único tope es el espacio libre en el disco del servidor.

```bash
# En el PC con GPU: la API escucha solo en su IP de Tailscale (tailscale ip -4)
NUBE_HOST=<IP-TAILSCALE-PC> ./scripts/iniciar-servidor.sh
# En la laptop (solo necesita Node): compila el cliente y lo abre a su red local
npm --prefix cliente ci && npm --prefix cliente run build
NUBE_API_URL=http://<IP-TAILSCALE-PC>:8080 NUBE_CLIENTE_HOST=0.0.0.0 ./scripts/iniciar-cliente.sh
```

El celular, conectado a la misma Wi-Fi que la laptop, abre `http://<IP-de-la-laptop>:5173` (`hostname -I` o `ip -4 addr` en la laptop). La laptop reenvía la subida y el avance a la API del PC por Tailscale. No expongas la API a Internet: no tiene autenticación.

Por HTTP, **Grabar con la cámara** abre la cámara nativa del teléfono, que guarda la rotación en el archivo.

### Con el servidor desde la terminal

```bash
./scripts/iniciar-servidor.sh                      # terminal 1
./scripts/procesar.sh ejemplo/torito.mp4           # terminal 2 -> resultados/torito/
```

`procesar.sh` usa la API: sube el video, muestra el avance, acepta las máscaras automáticas y descarga `malla.glb`, `malla.ply`, `nube.glb` y `nube.ply`. Para verlos, abre el cliente web y pulsa **Abrir modelo 3D** con un `.glb`: el archivo se muestra en el navegador y no se sube al servidor.

### Visor OpenGL de escritorio

`visor/visor.cpp` (C++ con GLUT) abre las mallas y nubes PLY del pipeline con su color, archivos OBJ (con color por vértice si lo traen) y nubes XYZ:

```bash
make -C visor                                   # requiere freeglut3-dev
./visor/visor resultados/torito/malla.obj
./visor/visor resultados/torito/nube.xyz
./visor/visor ejemplo/torito/intentos/1/malla.ply
```

| Tecla | Acción |
|---|---|
| Ratón (arrastrar) / flechas | Rotar |
| Rueda o `+` / `-` | Acercar / alejar |
| `P` / `W` / `F` | Puntos / alambre / sólido |
| `C` | Color del modelo o gris |
| `[` / `]` | Tamaño de punto |
| `R` / `Esc` | Reiniciar vista / salir |

El pipeline anota en la cabecera del PLY la orientación del objeto (comentario `nube_orientacion`); el visor la usa para mostrarlo centrado y derecho. `--captura imagen.ppm` dibuja una vez, guarda la imagen y sale.

### Sin navegador (línea de comandos)

```bash
mkdir -p trabajo && cp mi_video.mp4 trabajo/video
.venv/bin/python -m nube.pipeline trabajo preparar   # vistas, cámaras y máscaras
.venv/bin/python -m nube.pipeline trabajo nube       # trabajo/intentos/1/: nube.{ply,glb,xyz}, malla.{ply,glb,obj}
```

### Desde Python

```python
from nube import nucleo
motor = nucleo.motor()      # CUDA si hay GPU; NUBE_DISPOSITIVO=cpu fuerza la CPU
prof, conf = motor.barrido_planos(ref, fuentes, M, b, prof_min, prof_max)
xyz, rgb = motor.submuestreo_voxel(xyz, rgb, 0.01)
tsdf, peso, color = motor.integrar_tsdf(profs, colores, K, R, t, origen, tam_voxel, n, truncamiento)
vertices, colores, caras = motor.extraer_superficie(tsdf, peso, color, origen, tam_voxel)
```

## Configuración

Los parámetros están en `src/nube/config.py` (`ConfigVideo`, `ConfigDensa`, `ConfigMalla`). Para la malla, `resolucion` (vóxeles por lado, 256) controla el detalle y la memoria: 256³ usa ~180 MB. El perfil `ligero` (botón **Reducir resolución** tras un fallo, o automático si falta memoria) baja los mapas de profundidad a 512 px y la malla a 160³.

| Variable de entorno | Por defecto | Uso |
|---|---|---|
| `NUBE_HOST`, `NUBE_PUERTO` | `127.0.0.1`, `8080` | Dirección de la API |
| `NUBE_DATOS` | `./datos` | Carpeta de los trabajos |
| `NUBE_DISPOSITIVO` | `auto` | `cuda`, `cpu` o `auto` |
| `NUBE_LIMITE_S` | `5400` | Tiempo máximo por etapa |
| `NUBE_RETENCION_DIAS` | `0` | Borra trabajos inactivos (0 = nunca) |
| `NUBE_API_URL` | `http://127.0.0.1:8080` | Cliente: dirección de la API |
| `NUBE_CLIENTE_HOST`, `NUBE_CLIENTE_PUERTO` | `127.0.0.1`, `5173` | Cliente: dirección de escucha |

## Pruebas

```bash
.venv/bin/python -m pytest -q
```

- `test_nucleo.py`: el estéreo recupera un plano sintético; consistencia, retroproyección y vóxeles; **CPU y CUDA dan el mismo resultado**.
- `test_malla.py`: la malla de una esfera es cerrada, tiene las normales hacia fuera y encierra el volumen correcto (CPU = CUDA); fusión desde mapas de profundidad; y una esfera texturizada recorrida del estéreo a la malla.
- `test_servidor.py`: subida reanudable, propiedad de los trabajos, revisión de máscaras, SSE y descargas.
- `test_exportar.py`: PLY/GLB válidos y geometría de cámaras.


## Limitaciones

- La escala es relativa: sin una medida de referencia no hay centímetros reales.
- Superficies sin textura, brillantes o transparentes dan pocos puntos (el estéreo necesita textura) y dejan huecos en la malla: la TSDF no inventa superficie donde ninguna cámara midió profundidad.
- La parte de abajo del objeto (apoyada en la mesa) no se ve, así que la malla queda abierta por ahí.
- Si la máscara automática incluye parte de la mesa, la nube y la malla también la incluirán: corrígela en la revisión.
- La API no tiene autenticación: úsala en tu red local, no la publiques en Internet.
