// algoritmos_cpu.cpp
// Implementación de referencia en C++. Sirve cuando no hay GPU y para validar
// los kernels CUDA en las pruebas. Los bucles por píxel se paralelizan con OpenMP.
#include <algorithm>
#include <map>
#include <stdexcept>

#include "nube/algoritmos.hpp"

namespace nube::cpu {

namespace {

// Calcula profundidad y confianza para un píxel. Compartido con la versión CUDA
// a través de las funciones de comun.hpp.
void estimar_pixel(const float* ref, const float* fuentes, int num_fuentes, int ancho, int alto,
                   const Homografia* hs, const ParametrosBarrido& p, int u, int v,
                   float& prof, float& conf) {
    float mejor = -1.0f;
    int indice = -1;
    for (int i = 0; i < p.num_planos; ++i) {
        const float d = profundidad_plano(p, static_cast<float>(i));
        const float s = puntuacion_hipotesis<MAX_FUENTES>(ref, fuentes, num_fuentes, ancho, alto,
                                                          hs, u, v, d, p);
        if (s > mejor) {
            mejor = s;
            indice = i;
        }
    }
    if (indice < 0) {
        prof = 0.0f;
        conf = -1.0f;
        return;
    }
    float delta = 0.0f;
    if (indice > 0 && indice < p.num_planos - 1) {
        const float antes = puntuacion_hipotesis<MAX_FUENTES>(
            ref, fuentes, num_fuentes, ancho, alto, hs, u, v, profundidad_plano(p, indice - 1.0f), p);
        const float despues = puntuacion_hipotesis<MAX_FUENTES>(
            ref, fuentes, num_fuentes, ancho, alto, hs, u, v, profundidad_plano(p, indice + 1.0f), p);
        delta = refinamiento_parabolico(antes, mejor, despues);
    }
    prof = profundidad_plano(p, indice + delta);
    conf = mejor;
}

}  // namespace

void barrido_planos(const float* ref, const float* fuentes, int num_fuentes, int ancho, int alto,
                    const Homografia* hs, const ParametrosBarrido& p, float* prof, float* conf) {
    if (num_fuentes < 1 || num_fuentes > MAX_FUENTES)
        throw std::invalid_argument("El número de vistas fuente debe estar entre 1 y MAX_FUENTES.");
#pragma omp parallel for schedule(dynamic, 4)
    for (int v = 0; v < alto; ++v)
        for (int u = 0; u < ancho; ++u) {
            const int i = v * ancho + u;
            estimar_pixel(ref, fuentes, num_fuentes, ancho, alto, hs, p, u, v, prof[i], conf[i]);
        }
}

void filtro_consistencia(const float* profs, int num_vistas, int ancho, int alto,
                         const Camara* cams, const int* vecinos, int num_vecinos,
                         float umbral_px, float umbral_rel, int min_consistentes,
                         std::uint8_t* mascara) {
    const std::size_t pixeles = static_cast<std::size_t>(ancho) * alto;
#pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < num_vistas; ++r)
        for (int v = 0; v < alto; ++v)
            for (int u = 0; u < ancho; ++u) {
                const std::size_t i = r * pixeles + v * ancho + u;
                const float d = profs[i];
                int votos = 0;
                if (d > 0.0f) {
                    for (int k = 0; k < num_vecinos; ++k) {
                        const int j = vecinos[r * num_vecinos + k];
                        if (j < 0 || j == r) continue;
                        votos += consistente(cams[r], cams[j], profs + j * pixeles, ancho, alto, u,
                                             v, d, umbral_px, umbral_rel);
                    }
                }
                mascara[i] = d > 0.0f && votos >= min_consistentes;
            }
}

Puntos retroproyectar(const float* prof, const std::uint8_t* valido, const std::uint8_t* color,
                      int ancho, int alto, const Camara& cam) {
    Puntos salida;
    for (int v = 0; v < alto; ++v)
        for (int u = 0; u < ancho; ++u) {
            const int i = v * ancho + u;
            if (!valido[i] || !(prof[i] > 0.0f)) continue;
            const Vec3 X = retroproyectar_pixel(cam, static_cast<float>(u), static_cast<float>(v), prof[i]);
            salida.xyz.insert(salida.xyz.end(), {X.x, X.y, X.z});
            salida.rgb.insert(salida.rgb.end(), color + 3 * i, color + 3 * i + 3);
        }
    return salida;
}

Puntos submuestreo_voxel(const float* xyz, const std::uint8_t* rgb, std::size_t n, float tam_voxel) {
    if (!(tam_voxel > 0.0f)) throw std::invalid_argument("El tamaño de vóxel debe ser positivo.");
    struct Acumulado {
        double x = 0, y = 0, z = 0, r = 0, g = 0, b = 0;
        std::size_t n = 0;
    };
    // std::map ordena por clave: el resultado coincide en orden con la versión CUDA.
    std::map<std::uint64_t, Acumulado> celdas;
    for (std::size_t i = 0; i < n; ++i) {
        const float* p = xyz + 3 * i;
        Acumulado& a = celdas[clave_voxel(p[0], p[1], p[2], tam_voxel)];
        a.x += p[0]; a.y += p[1]; a.z += p[2];
        a.r += rgb[3 * i]; a.g += rgb[3 * i + 1]; a.b += rgb[3 * i + 2];
        ++a.n;
    }
    Puntos salida;
    salida.xyz.reserve(celdas.size() * 3);
    salida.rgb.reserve(celdas.size() * 3);
    for (const auto& [clave, a] : celdas) {
        const double k = 1.0 / a.n;
        salida.xyz.insert(salida.xyz.end(), {float(a.x * k), float(a.y * k), float(a.z * k)});
        salida.rgb.insert(salida.rgb.end(), {std::uint8_t(a.r * k + 0.5), std::uint8_t(a.g * k + 0.5),
                                             std::uint8_t(a.b * k + 0.5)});
    }
    return salida;
}

}  // namespace nube::cpu
