// malla_cpu.cpp
// Fusión TSDF y Surface Nets en C++ (referencia de la versión CUDA).
// La matemática por vóxel/celda/arista está en comun.hpp.
#include <stdexcept>

#include "nube/algoritmos.hpp"

namespace nube::cpu {

void integrar_tsdf(const float* profs, const std::uint8_t* colores, int num_vistas, int ancho,
                   int alto, const Camara* cams, const Volumen& vol, float* tsdf, float* peso,
                   std::uint8_t* color) {
    const int n = vol.n;
#pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                const std::size_t i = indice_voxel(x, y, z, n);
                integrar_voxel(profs, colores, num_vistas, ancho, alto, cams, vol, x, y, z, tsdf[i],
                               peso[i], color + 3 * i);
            }
}

Malla extraer_superficie(const float* tsdf, const float* peso, const std::uint8_t* color,
                         const Volumen& vol, float peso_min) {
    const int n = vol.n;
    if (n < 2) throw std::invalid_argument("La rejilla necesita al menos 2 vóxeles por lado.");
    Malla malla;

    // Paso 1: vértices, recorriendo las celdas en orden de índice (igual que la GPU).
    std::vector<int> id_vertice(static_cast<std::size_t>(n - 1) * (n - 1) * (n - 1), -1);
    for (int z = 0; z < n - 1; ++z)
        for (int y = 0; y < n - 1; ++y)
            for (int x = 0; x < n - 1; ++x) {
                Vec3 p, c;
                if (!vertice_celda(tsdf, peso, color, vol, peso_min, x, y, z, p, c)) continue;
                id_vertice[indice_celda(x, y, z, n)] = static_cast<int>(malla.vertices.size() / 3);
                malla.vertices.insert(malla.vertices.end(), {p.x, p.y, p.z});
                malla.colores.insert(malla.colores.end(),
                                     {std::uint8_t(c.x + 0.5f), std::uint8_t(c.y + 0.5f), std::uint8_t(c.z + 0.5f)});
            }

    // Paso 2: un cuadrilátero (dos triángulos) por arista que cruza la superficie.
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
                for (int eje = 0; eje < 3; ++eje) {
                    int q[4];
                    if (!cuadrilatero_arista(tsdf, peso, id_vertice.data(), vol, peso_min, x, y, z, eje, q))
                        continue;
                    malla.caras.insert(malla.caras.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
                }
    return malla;
}

}  // namespace nube::cpu
