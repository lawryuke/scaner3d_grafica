// comun.hpp
// Funciones matemáticas compartidas por la versión CPU (C++) y la versión CUDA.
//
// Todas las funciones se marcan con NUBE_HD para compilarse tanto en el host
// como en el dispositivo. Así, la CPU y la GPU calculan exactamente lo mismo y
// las pruebas pueden comparar ambos resultados.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define NUBE_HD __host__ __device__ __forceinline__
#else
#define NUBE_HD inline
#endif

namespace nube {

// Vector de 3 componentes en precisión simple.
struct Vec3 {
    float x, y, z;
};

// Matriz 3x3 en orden por filas (row-major).
struct Mat3 {
    float m[9];
};

NUBE_HD Vec3 mul(const Mat3& a, const Vec3& v) {
    return {a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z,
            a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
            a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z};
}

// Multiplica por la transpuesta: a^T * v.
NUBE_HD Vec3 mul_t(const Mat3& a, const Vec3& v) {
    return {a.m[0] * v.x + a.m[3] * v.y + a.m[6] * v.z,
            a.m[1] * v.x + a.m[4] * v.y + a.m[7] * v.z,
            a.m[2] * v.x + a.m[5] * v.y + a.m[8] * v.z};
}

NUBE_HD Vec3 suma(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
NUBE_HD Vec3 resta(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
NUBE_HD Vec3 escala(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }

// Modelo de cámara estenopeica (pinhole) sin distorsión.
// Convención de COLMAP: x_cam = R * X_mundo + t;  píxel = K * x_cam.
struct Camara {
    float fx, fy, cx, cy;
    Mat3 R;
    Vec3 t;
};

// Rayo desde el centro de la cámara hacia el píxel (u, v) con profundidad 1.
NUBE_HD Vec3 rayo_camara(const Camara& c, float u, float v) {
    return {(u - c.cx) / c.fx, (v - c.cy) / c.fy, 1.0f};
}

// Punto 3D en coordenadas del mundo para el píxel (u, v) a la profundidad d.
NUBE_HD Vec3 retroproyectar_pixel(const Camara& c, float u, float v, float d) {
    const Vec3 xc = escala(rayo_camara(c, u, v), d);
    return mul_t(c.R, resta(xc, c.t));  // R^T (x_cam - t)
}

// Proyecta un punto del mundo. Devuelve la profundidad en la cámara (z)
// y escribe el píxel en (u, v).
NUBE_HD float proyectar(const Camara& c, const Vec3& X, float& u, float& v) {
    const Vec3 xc = suma(mul(c.R, X), c.t);
    u = c.fx * xc.x / xc.z + c.cx;
    v = c.fy * xc.y / xc.z + c.cy;
    return xc.z;
}

// Lectura bilineal de una imagen en escala de grises (float, H x W).
// Fuera de la imagen devuelve NAN para que el llamador descarte la muestra.
NUBE_HD float bilineal(const float* img, int ancho, int alto, float u, float v) {
    if (u < 0.0f || v < 0.0f || u > ancho - 1.001f || v > alto - 1.001f) return NAN;
    const int x0 = static_cast<int>(u), y0 = static_cast<int>(v);
    const float ax = u - x0, ay = v - y0;
    const float* fila0 = img + y0 * ancho + x0;
    const float* fila1 = fila0 + ancho;
    return (1 - ay) * ((1 - ax) * fila0[0] + ax * fila0[1]) +
           ay * ((1 - ax) * fila1[0] + ax * fila1[1]);
}

// Homografía de profundidad usada por el plane sweep:
// p_fuente ~ d * M * [u, v, 1]^T + b
// con M = K_f R_f R_r^T K_r^-1  y  b = K_f (t_f - R_f R_r^T t_r).
struct Homografia {
    Mat3 M;
    Vec3 b;
};

NUBE_HD bool transferir(const Homografia& h, float u, float v, float d, float& uf, float& vf) {
    const Vec3 p = suma(escala(mul(h.M, Vec3{u, v, 1.0f}), d), h.b);
    if (p.z <= 1e-6f) return false;
    uf = p.x / p.z;
    vf = p.y / p.z;
    return true;
}

// Parámetros del estéreo multivista por barrido de planos.
struct ParametrosBarrido {
    float prof_min;      // profundidad mínima buscada
    float prof_max;      // profundidad máxima buscada
    int num_planos;      // hipótesis de profundidad (muestreadas en 1/d)
    int radio_ventana;   // la ventana tiene (2r+1)^2 muestras
    int paso_ventana;    // separación en píxeles entre muestras de la ventana
    int mejores_k;       // se promedian las k mejores vistas (tolera oclusiones)
};

// Profundidad de la hipótesis i. El muestreo es uniforme en profundidad inversa,
// que reparte mejor los planos cerca de la cámara.
NUBE_HD float profundidad_plano(const ParametrosBarrido& p, float i) {
    const float inv_min = 1.0f / p.prof_max, inv_max = 1.0f / p.prof_min;
    const float a = p.num_planos > 1 ? i / (p.num_planos - 1) : 0.0f;
    return 1.0f / (inv_min + a * (inv_max - inv_min));
}

// Correlación cruzada normalizada de media cero (ZNCC) entre la ventana del
// píxel de referencia y la ventana transferida a una vista fuente.
// Resultado en [-1, 1]; 1 es coincidencia perfecta. Devuelve -1 si la
// ventana sale de la imagen o no tiene textura.
NUBE_HD float zncc(const float* ref, const float* fuente, int ancho, int alto,
                   const Homografia& h, int u, int v, float d,
                   int radio, int paso) {
    float sr = 0, sf = 0, srr = 0, sff = 0, srf = 0;
    int n = 0;
    for (int dy = -radio; dy <= radio; ++dy) {
        for (int dx = -radio; dx <= radio; ++dx) {
            const int x = u + dx * paso, y = v + dy * paso;
            if (x < 0 || y < 0 || x >= ancho || y >= alto) return -1.0f;
            float uf, vf;
            if (!transferir(h, static_cast<float>(x), static_cast<float>(y), d, uf, vf)) return -1.0f;
            const float b = bilineal(fuente, ancho, alto, uf, vf);
            if (b != b) return -1.0f;  // NAN: fuera de la vista fuente
            const float a = ref[y * ancho + x];
            sr += a; sf += b; srr += a * a; sff += b * b; srf += a * b;
            ++n;
        }
    }
    const float var_r = srr - sr * sr / n, var_f = sff - sf * sf / n;
    const float minimo = 1e-4f * n;  // descarta zonas sin textura
    if (var_r < minimo || var_f < minimo) return -1.0f;
    return (srf - sr * sf / n) / sqrtf(var_r * var_f);
}

// Puntuación de una hipótesis: promedio de las k mejores ZNCC entre las vistas
// fuente. Se usan las mejores porque algunas vistas pueden estar ocluidas.
template <int MAX_FUENTES>
NUBE_HD float puntuacion_hipotesis(const float* ref, const float* fuentes, int num_fuentes,
                                   int ancho, int alto, const Homografia* hs,
                                   int u, int v, float d, const ParametrosBarrido& p) {
    float mejores[MAX_FUENTES];
    int k = p.mejores_k < num_fuentes ? p.mejores_k : num_fuentes;
    for (int i = 0; i < k; ++i) mejores[i] = -1.0f;
    const size_t pixeles = static_cast<size_t>(ancho) * alto;
    for (int s = 0; s < num_fuentes; ++s) {
        float c = zncc(ref, fuentes + s * pixeles, ancho, alto, hs[s], u, v, d,
                       p.radio_ventana, p.paso_ventana);
        // Inserción ordenada (de mayor a menor) en la lista corta de mejores.
        for (int i = 0; i < k; ++i) {
            if (c > mejores[i]) {
                const float tmp = mejores[i];
                mejores[i] = c;
                c = tmp;
            }
        }
    }
    float total = 0;
    for (int i = 0; i < k; ++i) total += mejores[i];
    return k > 0 ? total / k : -1.0f;
}

// Ajuste de una parábola a tres costos vecinos para obtener precisión
// subplano. Devuelve un desplazamiento en [-0.5, 0.5].
NUBE_HD float refinamiento_parabolico(float c_menos, float c0, float c_mas) {
    const float den = c_menos - 2.0f * c0 + c_mas;
    if (den >= -1e-6f) return 0.0f;  // no es un máximo
    float delta = 0.5f * (c_menos - c_mas) / den;
    return delta < -0.5f ? -0.5f : (delta > 0.5f ? 0.5f : delta);
}

// Píxel más cercano a (u, v). Devuelve false si cae fuera de la imagen.
NUBE_HD bool pixel_cercano(float u, float v, int ancho, int alto, int& xi, int& yi) {
    xi = static_cast<int>(floorf(u + 0.5f));
    yi = static_cast<int>(floorf(v + 0.5f));
    return xi >= 0 && yi >= 0 && xi < ancho && yi < alto;
}

// Comprueba si la profundidad de la referencia es coherente con la de otra vista:
// el punto se proyecta a la vista vecina, se lee su profundidad, se retroproyecta
// y se vuelve a proyectar a la referencia. Es la prueba geométrica clásica de
// fusión de mapas de profundidad.
NUBE_HD bool consistente(const Camara& ref, const Camara& vec, const float* prof_vecina,
                         int ancho, int alto, int u, int v, float d,
                         float umbral_px, float umbral_rel) {
    const Vec3 X = retroproyectar_pixel(ref, static_cast<float>(u), static_cast<float>(v), d);
    float uv, vv;
    if (proyectar(vec, X, uv, vv) <= 0.0f) return false;
    int xi, yi;
    if (!pixel_cercano(uv, vv, ancho, alto, xi, yi)) return false;
    const float dv = prof_vecina[yi * ancho + xi];
    if (!(dv > 0.0f)) return false;
    const Vec3 Y = retroproyectar_pixel(vec, static_cast<float>(xi), static_cast<float>(yi), dv);
    float ur, vr;
    const float dr = proyectar(ref, Y, ur, vr);
    if (dr <= 0.0f) return false;
    const float du = ur - u, dvv = vr - v;
    return du * du + dvv * dvv < umbral_px * umbral_px && fabsf(dr - d) < umbral_rel * d;
}

// Índice de vóxel en un eje, desplazado para que sea positivo (21 bits).
NUBE_HD std::uint64_t indice_eje(float c, float tam) {
    const std::int64_t limite = (1LL << 21) - 1;
    std::int64_t i = static_cast<std::int64_t>(floorf(c / tam)) + (1LL << 20);
    i = i < 0 ? 0 : (i > limite ? limite : i);
    return static_cast<std::uint64_t>(i);
}

// Clave entera de 64 bits que identifica el vóxel que contiene (x, y, z).
NUBE_HD std::uint64_t clave_voxel(float x, float y, float z, float tam) {
    return (indice_eje(x, tam) << 42) | (indice_eje(y, tam) << 21) | indice_eje(z, tam);
}

// ===========================================================================
// Malla: fusión volumétrica (TSDF) y extracción de superficie (Surface Nets)
// ===========================================================================

// Rejilla cúbica de n^3 vóxeles. El vóxel (x, y, z) está en origen + (x, y, z) * tam
// y se guarda en el índice (z * n + y) * n + x (x varía más rápido).
struct Volumen {
    Vec3 origen;
    float tam;            // lado del vóxel
    int n;                // vóxeles por lado
    float truncamiento;   // distancia máxima representada (en unidades del mundo)
};

NUBE_HD std::size_t indice_voxel(int x, int y, int z, int n) {
    return (static_cast<std::size_t>(z) * n + y) * n + x;
}

// TSDF de un vóxel: promedio, entre todas las vistas que lo ven, de la distancia
// con signo a la superficie medida a lo largo del rayo (positiva delante de la
// superficie, negativa detrás), truncada y normalizada a [-1, 1].
// Los vóxeles a más de 'truncamiento' detrás de la superficie no se actualizan:
// esa zona está oculta y no se sabe si es objeto o vacío.
// peso = número de vistas que aportaron; color = promedio cerca de la superficie.
NUBE_HD void integrar_voxel(const float* profs, const std::uint8_t* colores, int num_vistas,
                            int ancho, int alto, const Camara* cams, const Volumen& vol,
                            int x, int y, int z, float& tsdf, float& peso, std::uint8_t* color) {
    const Vec3 X{vol.origen.x + x * vol.tam, vol.origen.y + y * vol.tam, vol.origen.z + z * vol.tam};
    const std::size_t pixeles = static_cast<std::size_t>(ancho) * alto;
    float suma = 0, n = 0, r = 0, g = 0, b = 0, nc = 0;
    for (int v = 0; v < num_vistas; ++v) {
        float u, w;
        const float zc = proyectar(cams[v], X, u, w);
        int xi, yi;
        if (zc <= 0.0f || !pixel_cercano(u, w, ancho, alto, xi, yi)) continue;
        const std::size_t p = v * pixeles + static_cast<std::size_t>(yi) * ancho + xi;
        const float d = profs[p];
        if (!(d > 0.0f)) continue;
        const float sdf = d - zc;
        if (sdf < -vol.truncamiento) continue;
        suma += fminf(1.0f, sdf / vol.truncamiento);
        n += 1.0f;
        if (sdf < vol.truncamiento) {
            r += colores[3 * p]; g += colores[3 * p + 1]; b += colores[3 * p + 2];
            nc += 1.0f;
        }
    }
    tsdf = n > 0 ? suma / n : 1.0f;
    peso = n;
    const float k = nc > 0 ? 1.0f / nc : 0.0f;
    color[0] = static_cast<std::uint8_t>(r * k + 0.5f);
    color[1] = static_cast<std::uint8_t>(g * k + 0.5f);
    color[2] = static_cast<std::uint8_t>(b * k + 0.5f);
}

// Surface Nets, paso 1: un vértice por celda (cubo de 8 vóxeles) que cruza la
// superficie. El vértice es el promedio de los puntos donde la TSDF vale cero
// en las aristas de la celda; el color se interpola igual.
// Devuelve false si la celda no cruza la superficie o tiene esquinas sin observar.
NUBE_HD bool vertice_celda(const float* tsdf, const float* peso, const std::uint8_t* color,
                           const Volumen& vol, float peso_min, int x, int y, int z,
                           Vec3& posicion, Vec3& rgb) {
    float valor[8];
    std::size_t indice[8];
    int signos = 0;  // bit c = 1 si la esquina c está dentro del objeto (tsdf < 0)
    for (int c = 0; c < 8; ++c) {
        indice[c] = indice_voxel(x + (c & 1), y + ((c >> 1) & 1), z + ((c >> 2) & 1), vol.n);
        if (peso[indice[c]] < peso_min) return false;
        valor[c] = tsdf[indice[c]];
        if (valor[c] < 0.0f) signos |= 1 << c;
    }
    if (signos == 0 || signos == 255) return false;

    Vec3 p{0, 0, 0}, col{0, 0, 0};
    int cruces = 0;
    // Las 12 aristas unen esquinas que difieren en un solo bit.
    for (int a = 0; a < 8; ++a) {
        for (int bit = 1; bit < 8; bit <<= 1) {
            if (a & bit) continue;
            const int b = a | bit;
            if (((signos >> a) & 1) == ((signos >> b) & 1)) continue;
            const float t = valor[a] / (valor[a] - valor[b]);
            p.x += (a & 1) + t * ((b & 1) - (a & 1));
            p.y += ((a >> 1) & 1) + t * (((b >> 1) & 1) - ((a >> 1) & 1));
            p.z += ((a >> 2) & 1) + t * (((b >> 2) & 1) - ((a >> 2) & 1));
            const std::uint8_t* ca = color + 3 * indice[a];
            const std::uint8_t* cb = color + 3 * indice[b];
            col.x += ca[0] + t * (cb[0] - ca[0]);
            col.y += ca[1] + t * (cb[1] - ca[1]);
            col.z += ca[2] + t * (cb[2] - ca[2]);
            ++cruces;
        }
    }
    const float k = 1.0f / cruces;
    posicion = {vol.origen.x + (x + p.x * k) * vol.tam, vol.origen.y + (y + p.y * k) * vol.tam,
                vol.origen.z + (z + p.z * k) * vol.tam};
    rgb = escala(col, k);
    return true;
}

NUBE_HD std::size_t indice_celda(int x, int y, int z, int n) {
    return (static_cast<std::size_t>(z) * (n - 1) + y) * (n - 1) + x;
}

// Surface Nets, paso 2: cada arista de la rejilla (del vóxel p al vóxel p + e_eje)
// que cruza la superficie genera un cuadrilátero que une los vértices de las 4
// celdas que comparten esa arista. Escribe los 4 índices de vértice en 'quad',
// ordenados para que la normal apunte hacia fuera del objeto.
NUBE_HD bool cuadrilatero_arista(const float* tsdf, const float* peso, const int* id_vertice,
                                 const Volumen& vol, float peso_min, int x, int y, int z,
                                 int eje, int* quad) {
    const int n = vol.n;
    int p[3] = {x, y, z};
    int q[3] = {x, y, z};
    q[eje] += 1;
    if (q[eje] >= n) return false;
    const int ejeu = (eje + 1) % 3, ejev = (eje + 2) % 3;
    // Las celdas vecinas usan p[u]-1..p[u] y p[v]-1..p[v]; deben existir.
    if (p[ejeu] < 1 || p[ejev] < 1 || p[ejeu] > n - 2 || p[ejev] > n - 2) return false;

    const std::size_t ip = indice_voxel(p[0], p[1], p[2], n), iq = indice_voxel(q[0], q[1], q[2], n);
    if (peso[ip] < peso_min || peso[iq] < peso_min) return false;
    const bool dentro_p = tsdf[ip] < 0.0f, dentro_q = tsdf[iq] < 0.0f;
    if (dentro_p == dentro_q) return false;

    // Celdas en orden antihorario visto desde +eje: (u-1,v-1), (u,v-1), (u,v), (u-1,v).
    const int du[4] = {-1, 0, 0, -1}, dv[4] = {-1, -1, 0, 0};
    int ids[4];
    for (int k = 0; k < 4; ++k) {
        int c[3] = {p[0], p[1], p[2]};
        c[ejeu] += du[k];
        c[ejev] += dv[k];
        ids[k] = id_vertice[indice_celda(c[0], c[1], c[2], n)];
        if (ids[k] < 0) return false;
    }
    // Ese orden da una normal hacia +eje. El exterior (tsdf >= 0) debe quedar del lado
    // de la normal: si el exterior está en p (lado -eje), se invierte el orden.
    for (int k = 0; k < 4; ++k) quad[k] = dentro_p ? ids[k] : ids[3 - k];
    return true;
}

// Número máximo de vistas fuente por vista de referencia.
constexpr int MAX_FUENTES = 8;

}  // namespace nube
