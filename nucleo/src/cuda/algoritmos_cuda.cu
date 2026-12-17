// algoritmos_cuda.cu
// Kernels CUDA del núcleo. La matemática por píxel vive en comun.hpp y es la
// misma que usa la versión CPU; aquí solo se organiza el trabajo en la GPU.
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>

#include <stdexcept>

#include "memoria.cuh"
#include "nube/algoritmos.hpp"

namespace nube::cuda {

namespace {

constexpr unsigned HILOS = 256;

// ---------------------------------------------------------------------------
// Barrido de planos: un hilo por píxel de la vista de referencia.
// Cada hilo prueba todas las profundidades y guarda la de mayor ZNCC.
// ---------------------------------------------------------------------------
__global__ void kernel_barrido(const float* ref, const float* fuentes, int num_fuentes, int ancho,
                               int alto, const Homografia* hs, ParametrosBarrido p, float* prof,
                               float* conf) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (u >= ancho || v >= alto) return;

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
    const int k = v * ancho + u;
    if (indice < 0) {
        prof[k] = 0.0f;
        conf[k] = -1.0f;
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
    prof[k] = profundidad_plano(p, indice + delta);
    conf[k] = mejor;
}

// ---------------------------------------------------------------------------
// Consistencia geométrica: un hilo por píxel de cada vista.
// ---------------------------------------------------------------------------
__global__ void kernel_consistencia(const float* profs, int num_vistas, int ancho, int alto,
                                    const Camara* cams, const int* vecinos, int num_vecinos,
                                    float umbral_px, float umbral_rel, int min_consistentes,
                                    std::uint8_t* mascara) {
    const std::size_t pixeles = static_cast<std::size_t>(ancho) * alto;
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= pixeles * num_vistas) return;
    const int r = static_cast<int>(i / pixeles);
    const int resto = static_cast<int>(i % pixeles);
    const int u = resto % ancho, v = resto / ancho;
    const float d = profs[i];
    int votos = 0;
    if (d > 0.0f) {
        for (int k = 0; k < num_vecinos; ++k) {
            const int j = vecinos[r * num_vecinos + k];
            if (j < 0 || j == r) continue;
            votos += consistente(cams[r], cams[j], profs + j * pixeles, ancho, alto, u, v, d,
                                 umbral_px, umbral_rel);
        }
    }
    mascara[i] = d > 0.0f && votos >= min_consistentes;
}

// ---------------------------------------------------------------------------
// Retroproyección en dos pasos para conservar el orden de los píxeles:
// 1) marcar los píxeles válidos, 2) tras una suma prefija, escribir cada punto
//    en su posición final. El resultado es idéntico al de la CPU.
// ---------------------------------------------------------------------------
__global__ void kernel_marcar_validos(const float* prof, const std::uint8_t* valido, int n,
                                      unsigned* bandera) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) bandera[i] = valido[i] && prof[i] > 0.0f;
}

__global__ void kernel_retroproyectar(const float* prof, const unsigned* bandera,
                                      const unsigned* posicion, const std::uint8_t* color,
                                      int ancho, int n, Camara cam, float* xyz, std::uint8_t* rgb) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !bandera[i]) return;
    const unsigned o = posicion[i];
    const Vec3 X = retroproyectar_pixel(cam, static_cast<float>(i % ancho),
                                        static_cast<float>(i / ancho), prof[i]);
    xyz[3 * o] = X.x;
    xyz[3 * o + 1] = X.y;
    xyz[3 * o + 2] = X.z;
    for (int c = 0; c < 3; ++c) rgb[3 * o + c] = color[3 * i + c];
}

// ---------------------------------------------------------------------------
// Submuestreo por vóxel: claves -> ordenar -> reducir por clave -> promediar.
// ---------------------------------------------------------------------------
struct Acumulado {
    float x, y, z, r, g, b, n;
    __host__ __device__ Acumulado operator+(const Acumulado& o) const {
        return {x + o.x, y + o.y, z + o.z, r + o.r, g + o.g, b + o.b, n + o.n};
    }
};

__global__ void kernel_claves(const float* xyz, const std::uint8_t* rgb, std::size_t n, float tam,
                              std::uint64_t* claves, Acumulado* valores) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const float* p = xyz + 3 * i;
    claves[i] = clave_voxel(p[0], p[1], p[2], tam);
    valores[i] = {p[0], p[1], p[2], float(rgb[3 * i]), float(rgb[3 * i + 1]), float(rgb[3 * i + 2]), 1.0f};
}

__global__ void kernel_promediar(const Acumulado* sumas, std::size_t n, float* xyz, std::uint8_t* rgb) {
    const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const Acumulado a = sumas[i];
    const float k = 1.0f / a.n;
    xyz[3 * i] = a.x * k;
    xyz[3 * i + 1] = a.y * k;
    xyz[3 * i + 2] = a.z * k;
    rgb[3 * i] = static_cast<std::uint8_t>(a.r * k + 0.5f);
    rgb[3 * i + 1] = static_cast<std::uint8_t>(a.g * k + 0.5f);
    rgb[3 * i + 2] = static_cast<std::uint8_t>(a.b * k + 0.5f);
}

}  // namespace

bool disponible() {
    int dispositivos = 0;
    return cudaGetDeviceCount(&dispositivos) == cudaSuccess && dispositivos > 0;
}

void barrido_planos(const float* ref, const float* fuentes, int num_fuentes, int ancho, int alto,
                    const Homografia* hs, const ParametrosBarrido& p, float* prof, float* conf) {
    if (num_fuentes < 1 || num_fuentes > MAX_FUENTES)
        throw std::invalid_argument("El número de vistas fuente debe estar entre 1 y MAX_FUENTES.");
    const std::size_t pixeles = static_cast<std::size_t>(ancho) * alto;
    Bufer<float> d_ref(ref, pixeles), d_fuentes(fuentes, pixeles * num_fuentes);
    Bufer<Homografia> d_hs(hs, num_fuentes);
    Bufer<float> d_prof(pixeles), d_conf(pixeles);

    const dim3 hilos(16, 16);
    const dim3 rejilla(bloques(ancho, hilos.x), bloques(alto, hilos.y));
    kernel_barrido<<<rejilla, hilos>>>(d_ref.get(), d_fuentes.get(), num_fuentes, ancho, alto,
                                       d_hs.get(), p, d_prof.get(), d_conf.get());
    comprobar_kernel("kernel_barrido");
    d_prof.bajar(prof);
    d_conf.bajar(conf);
}

void filtro_consistencia(const float* profs, int num_vistas, int ancho, int alto,
                         const Camara* cams, const int* vecinos, int num_vecinos,
                         float umbral_px, float umbral_rel, int min_consistentes,
                         std::uint8_t* mascara) {
    const std::size_t total = static_cast<std::size_t>(ancho) * alto * num_vistas;
    Bufer<float> d_profs(profs, total);
    Bufer<Camara> d_cams(cams, num_vistas);
    Bufer<int> d_vecinos(vecinos, static_cast<std::size_t>(num_vistas) * num_vecinos);
    Bufer<std::uint8_t> d_mascara(total);
    kernel_consistencia<<<bloques(total, HILOS), HILOS>>>(
        d_profs.get(), num_vistas, ancho, alto, d_cams.get(), d_vecinos.get(), num_vecinos,
        umbral_px, umbral_rel, min_consistentes, d_mascara.get());
    comprobar_kernel("kernel_consistencia");
    d_mascara.bajar(mascara);
}

Puntos retroproyectar(const float* prof, const std::uint8_t* valido, const std::uint8_t* color,
                      int ancho, int alto, const Camara& cam) {
    const int n = ancho * alto;
    Bufer<float> d_prof(prof, n);
    Bufer<std::uint8_t> d_valido(valido, n), d_color(color, 3 * static_cast<std::size_t>(n));
    Bufer<unsigned> d_bandera(n), d_posicion(n);

    kernel_marcar_validos<<<bloques(n, HILOS), HILOS>>>(d_prof.get(), d_valido.get(), n, d_bandera.get());
    comprobar_kernel("kernel_marcar_validos");
    const std::size_t total = prefijos(d_bandera, d_posicion);

    Puntos salida;
    salida.xyz.resize(3 * total);
    salida.rgb.resize(3 * total);
    if (total) {
        Bufer<float> d_xyz(3 * total);
        Bufer<std::uint8_t> d_rgb(3 * total);
        kernel_retroproyectar<<<bloques(n, HILOS), HILOS>>>(d_prof.get(), d_bandera.get(),
                                                            d_posicion.get(), d_color.get(), ancho,
                                                            n, cam, d_xyz.get(), d_rgb.get());
        comprobar_kernel("kernel_retroproyectar");
        d_xyz.bajar(salida.xyz.data());
        d_rgb.bajar(salida.rgb.data());
    }
    return salida;
}

Puntos submuestreo_voxel(const float* xyz, const std::uint8_t* rgb, std::size_t n, float tam_voxel) {
    if (!(tam_voxel > 0.0f)) throw std::invalid_argument("El tamaño de vóxel debe ser positivo.");
    Puntos salida;
    if (n == 0) return salida;

    Bufer<float> d_xyz(xyz, 3 * n);
    Bufer<std::uint8_t> d_rgb(rgb, 3 * n);
    thrust::device_vector<std::uint64_t> claves(n), claves_unicas(n);
    thrust::device_vector<Acumulado> valores(n), sumas(n);
    kernel_claves<<<bloques(n, HILOS), HILOS>>>(d_xyz.get(), d_rgb.get(), n, tam_voxel,
                                                thrust::raw_pointer_cast(claves.data()),
                                                thrust::raw_pointer_cast(valores.data()));
    comprobar_kernel("kernel_claves");

    // Los puntos del mismo vóxel quedan contiguos y se suman en un solo paso.
    thrust::sort_by_key(claves.begin(), claves.end(), valores.begin());
    const auto fin = thrust::reduce_by_key(claves.begin(), claves.end(), valores.begin(),
                                           claves_unicas.begin(), sumas.begin());
    const std::size_t m = fin.first - claves_unicas.begin();

    Bufer<float> d_salida_xyz(3 * m);
    Bufer<std::uint8_t> d_salida_rgb(3 * m);
    kernel_promediar<<<bloques(m, HILOS), HILOS>>>(thrust::raw_pointer_cast(sumas.data()), m,
                                                   d_salida_xyz.get(), d_salida_rgb.get());
    comprobar_kernel("kernel_promediar");
    salida.xyz.resize(3 * m);
    salida.rgb.resize(3 * m);
    d_salida_xyz.bajar(salida.xyz.data());
    d_salida_rgb.bajar(salida.rgb.data());
    return salida;
}

}  // namespace nube::cuda
