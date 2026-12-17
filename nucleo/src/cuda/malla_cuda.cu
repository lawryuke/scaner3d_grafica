// malla_cuda.cu
// Fusión TSDF y Surface Nets en la GPU.
//
// La extracción se hace en dos pasos con "marcar, sumar prefijos y escribir",
// de modo que cada hilo sabe dónde escribir su vértice o sus triángulos sin
// operaciones atómicas. El resultado sale en el mismo orden que en la CPU.
#include <stdexcept>

#include "memoria.cuh"
#include "nube/algoritmos.hpp"

namespace nube::cuda {

namespace {

constexpr unsigned HILOS = 256;

// Un hilo por vóxel: recorre todas las vistas y promedia la distancia truncada.
__global__ void kernel_integrar(const float* profs, const std::uint8_t* colores, int num_vistas,
                                int ancho, int alto, const Camara* cams, Volumen vol, float* tsdf,
                                float* peso, std::uint8_t* color) {
    const std::size_t total = static_cast<std::size_t>(vol.n) * vol.n * vol.n;
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    const int x = static_cast<int>(i % vol.n);
    const int y = static_cast<int>((i / vol.n) % vol.n);
    const int z = static_cast<int>(i / (static_cast<std::size_t>(vol.n) * vol.n));
    integrar_voxel(profs, colores, num_vistas, ancho, alto, cams, vol, x, y, z, tsdf[i], peso[i],
                   color + 3 * i);
}

// Coordenadas (x, y, z) de la celda con índice lineal i (celdas de (n-1)^3).
__device__ void coordenadas_celda(std::size_t i, int n, int& x, int& y, int& z) {
    const int m = n - 1;
    x = static_cast<int>(i % m);
    y = static_cast<int>((i / m) % m);
    z = static_cast<int>(i / (static_cast<std::size_t>(m) * m));
}

// Paso 1a: 1 si la celda produce un vértice.
__global__ void kernel_marcar_celdas(const float* tsdf, const float* peso, const std::uint8_t* color,
                                     Volumen vol, float peso_min, std::size_t celdas, unsigned* bandera) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= celdas) return;
    int x, y, z;
    coordenadas_celda(i, vol.n, x, y, z);
    Vec3 p, c;
    bandera[i] = vertice_celda(tsdf, peso, color, vol, peso_min, x, y, z, p, c);
}

// Paso 1b: escribe el vértice en su posición final y anota su id en la celda.
__global__ void kernel_vertices(const float* tsdf, const float* peso, const std::uint8_t* color,
                                Volumen vol, float peso_min, std::size_t celdas,
                                const unsigned* bandera, const unsigned* posicion, int* id_vertice,
                                float* vertices, std::uint8_t* colores) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= celdas) return;
    if (!bandera[i]) {
        id_vertice[i] = -1;
        return;
    }
    int x, y, z;
    coordenadas_celda(i, vol.n, x, y, z);
    Vec3 p, c;
    vertice_celda(tsdf, peso, color, vol, peso_min, x, y, z, p, c);
    const unsigned o = posicion[i];
    id_vertice[i] = static_cast<int>(o);
    vertices[3 * o] = p.x;
    vertices[3 * o + 1] = p.y;
    vertices[3 * o + 2] = p.z;
    colores[3 * o] = static_cast<std::uint8_t>(c.x + 0.5f);
    colores[3 * o + 1] = static_cast<std::uint8_t>(c.y + 0.5f);
    colores[3 * o + 2] = static_cast<std::uint8_t>(c.z + 0.5f);
}

// Paso 2: un hilo por (vóxel, eje). En modo "marcar" solo indica si hay cuadrilátero;
// en modo "escribir" guarda sus dos triángulos.
__global__ void kernel_caras(const float* tsdf, const float* peso, const int* id_vertice, Volumen vol,
                             float peso_min, std::size_t aristas, unsigned* bandera,
                             const unsigned* posicion, int* caras) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= aristas) return;
    const int eje = static_cast<int>(i % 3);
    const std::size_t v = i / 3;
    const int x = static_cast<int>(v % vol.n);
    const int y = static_cast<int>((v / vol.n) % vol.n);
    const int z = static_cast<int>(v / (static_cast<std::size_t>(vol.n) * vol.n));
    int q[4];
    const bool hay = cuadrilatero_arista(tsdf, peso, id_vertice, vol, peso_min, x, y, z, eje, q);
    if (posicion == nullptr) {
        bandera[i] = hay;
        return;
    }
    if (!hay) return;
    int* t = caras + 6 * static_cast<std::size_t>(posicion[i]);
    t[0] = q[0]; t[1] = q[1]; t[2] = q[2];
    t[3] = q[0]; t[4] = q[2]; t[5] = q[3];
}

}  // namespace

void integrar_tsdf(const float* profs, const std::uint8_t* colores, int num_vistas, int ancho,
                   int alto, const Camara* cams, const Volumen& vol, float* tsdf, float* peso,
                   std::uint8_t* color) {
    const std::size_t pixeles = static_cast<std::size_t>(ancho) * alto * num_vistas;
    const std::size_t total = static_cast<std::size_t>(vol.n) * vol.n * vol.n;
    Bufer<float> d_profs(profs, pixeles);
    Bufer<std::uint8_t> d_colores(colores, 3 * pixeles);
    Bufer<Camara> d_cams(cams, num_vistas);
    Bufer<float> d_tsdf(total), d_peso(total);
    Bufer<std::uint8_t> d_color(3 * total);
    kernel_integrar<<<bloques(total, HILOS), HILOS>>>(d_profs.get(), d_colores.get(), num_vistas, ancho,
                                                      alto, d_cams.get(), vol, d_tsdf.get(),
                                                      d_peso.get(), d_color.get());
    comprobar_kernel("kernel_integrar");
    d_tsdf.bajar(tsdf);
    d_peso.bajar(peso);
    d_color.bajar(color);
}

Malla extraer_superficie(const float* tsdf, const float* peso, const std::uint8_t* color,
                         const Volumen& vol, float peso_min) {
    const int n = vol.n;
    if (n < 2) throw std::invalid_argument("La rejilla necesita al menos 2 vóxeles por lado.");
    const std::size_t voxeles = static_cast<std::size_t>(n) * n * n;
    const std::size_t celdas = static_cast<std::size_t>(n - 1) * (n - 1) * (n - 1);
    Bufer<float> d_tsdf(tsdf, voxeles), d_peso(peso, voxeles);
    Bufer<std::uint8_t> d_color(color, 3 * voxeles);
    Malla malla;

    // Paso 1: vértices.
    Bufer<unsigned> bandera(celdas), posicion(celdas);
    Bufer<int> id_vertice(celdas);
    kernel_marcar_celdas<<<bloques(celdas, HILOS), HILOS>>>(d_tsdf.get(), d_peso.get(), d_color.get(),
                                                            vol, peso_min, celdas, bandera.get());
    comprobar_kernel("kernel_marcar_celdas");
    const std::size_t num_vertices = prefijos(bandera, posicion);
    Bufer<float> d_vertices(3 * num_vertices);
    Bufer<std::uint8_t> d_colores(3 * num_vertices);
    kernel_vertices<<<bloques(celdas, HILOS), HILOS>>>(d_tsdf.get(), d_peso.get(), d_color.get(), vol,
                                                       peso_min, celdas, bandera.get(), posicion.get(),
                                                       id_vertice.get(), d_vertices.get(), d_colores.get());
    comprobar_kernel("kernel_vertices");
    malla.vertices.resize(3 * num_vertices);
    malla.colores.resize(3 * num_vertices);
    d_vertices.bajar(malla.vertices.data());
    d_colores.bajar(malla.colores.data());

    // Paso 2: caras (dos triángulos por cuadrilátero).
    const std::size_t aristas = 3 * voxeles;
    Bufer<unsigned> bandera_aristas(aristas), posicion_aristas(aristas);
    kernel_caras<<<bloques(aristas, HILOS), HILOS>>>(d_tsdf.get(), d_peso.get(), id_vertice.get(), vol,
                                                     peso_min, aristas, bandera_aristas.get(), nullptr, nullptr);
    comprobar_kernel("kernel_caras (marcar)");
    const std::size_t num_quads = prefijos(bandera_aristas, posicion_aristas);
    Bufer<int> d_caras(6 * num_quads);
    if (num_quads) {
        kernel_caras<<<bloques(aristas, HILOS), HILOS>>>(d_tsdf.get(), d_peso.get(), id_vertice.get(), vol,
                                                         peso_min, aristas, bandera_aristas.get(),
                                                         posicion_aristas.get(), d_caras.get());
        comprobar_kernel("kernel_caras (escribir)");
    }
    malla.caras.resize(6 * num_quads);
    d_caras.bajar(malla.caras.data());
    return malla;
}

}  // namespace nube::cuda
