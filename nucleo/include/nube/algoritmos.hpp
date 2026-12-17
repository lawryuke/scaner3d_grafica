// algoritmos.hpp
// Interfaz pública del núcleo. Cada algoritmo tiene dos implementaciones con la
// misma firma: nube::cpu (C++ con OpenMP) y nube::cuda (kernels en la GPU).
// Ambas reciben y devuelven memoria del host; la versión CUDA copia los datos
// a la GPU internamente.
//
// Formatos (todas las imágenes tienen el mismo tamaño ancho x alto):
//   ref       H*W floats en escala de grises [0, 1]
//   fuentes   S*H*W floats (S vistas fuente, S <= MAX_FUENTES)
//   profs     V*H*W floats; 0 indica "sin profundidad"
//   vecinos   V*N enteros; -1 indica un hueco
//   color     H*W*3 bytes RGB
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "nube/comun.hpp"

namespace nube {

// Puntos 3D con color.
struct Puntos {
    std::vector<float> xyz;         // 3 floats por punto
    std::vector<std::uint8_t> rgb;  // 3 bytes por punto
    std::size_t cantidad() const { return xyz.size() / 3; }
};

// Malla triangular con color por vértice.
struct Malla {
    std::vector<float> vertices;         // 3 floats por vértice
    std::vector<std::uint8_t> colores;   // 3 bytes por vértice
    std::vector<std::int32_t> caras;     // 3 índices por triángulo
};

namespace cpu {

// Estéreo multivista por barrido de planos para una vista de referencia.
// Escribe la profundidad estimada (prof) y su confianza ZNCC (conf).
void barrido_planos(const float* ref, const float* fuentes, int num_fuentes, int ancho, int alto,
                    const Homografia* hs, const ParametrosBarrido& p, float* prof, float* conf);

// Marca con 1 los píxeles cuya profundidad coincide con al menos
// min_consistentes vistas vecinas.
void filtro_consistencia(const float* profs, int num_vistas, int ancho, int alto,
                         const Camara* cams, const int* vecinos, int num_vecinos,
                         float umbral_px, float umbral_rel, int min_consistentes,
                         std::uint8_t* mascara);

// Convierte los píxeles válidos de un mapa de profundidad en puntos con color.
Puntos retroproyectar(const float* prof, const std::uint8_t* valido, const std::uint8_t* color,
                      int ancho, int alto, const Camara& cam);

// Reduce la nube a un punto por vóxel (promedio de posición y color).
Puntos submuestreo_voxel(const float* xyz, const std::uint8_t* rgb, std::size_t n, float tam_voxel);

// Fusiona los mapas de profundidad (V,H,W; 0 = sin dato) y sus colores (V,H,W,3)
// en una TSDF de n^3 vóxeles. Salidas: tsdf y peso (n^3 floats), color (n^3*3 bytes).
void integrar_tsdf(const float* profs, const std::uint8_t* colores, int num_vistas, int ancho,
                   int alto, const Camara* cams, const Volumen& vol, float* tsdf, float* peso,
                   std::uint8_t* color);

// Extrae la superficie tsdf = 0 con Surface Nets (solo donde peso >= peso_min).
Malla extraer_superficie(const float* tsdf, const float* peso, const std::uint8_t* color,
                         const Volumen& vol, float peso_min);

}  // namespace cpu

namespace cuda {

// Indica si hay una GPU NVIDIA utilizable en tiempo de ejecución.
bool disponible();

// Mismas operaciones que nube::cpu, ejecutadas con kernels CUDA.
void barrido_planos(const float* ref, const float* fuentes, int num_fuentes, int ancho, int alto,
                    const Homografia* hs, const ParametrosBarrido& p, float* prof, float* conf);

void filtro_consistencia(const float* profs, int num_vistas, int ancho, int alto,
                         const Camara* cams, const int* vecinos, int num_vecinos,
                         float umbral_px, float umbral_rel, int min_consistentes,
                         std::uint8_t* mascara);

Puntos retroproyectar(const float* prof, const std::uint8_t* valido, const std::uint8_t* color,
                      int ancho, int alto, const Camara& cam);

Puntos submuestreo_voxel(const float* xyz, const std::uint8_t* rgb, std::size_t n, float tam_voxel);

// Fusiona los mapas de profundidad (V,H,W; 0 = sin dato) y sus colores (V,H,W,3)
// en una TSDF de n^3 vóxeles. Salidas: tsdf y peso (n^3 floats), color (n^3*3 bytes).
void integrar_tsdf(const float* profs, const std::uint8_t* colores, int num_vistas, int ancho,
                   int alto, const Camara* cams, const Volumen& vol, float* tsdf, float* peso,
                   std::uint8_t* color);

// Extrae la superficie tsdf = 0 con Surface Nets (solo donde peso >= peso_min).
Malla extraer_superficie(const float* tsdf, const float* peso, const std::uint8_t* color,
                         const Volumen& vol, float peso_min);

}  // namespace cuda

}  // namespace nube
