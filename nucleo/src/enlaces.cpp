// enlaces.cpp
// Enlaces de Python (pybind11). Exponen el módulo nube._nucleo con dos
// submódulos de idéntica interfaz:
//   nube._nucleo.cpu   implementación C++
//   nube._nucleo.cuda  implementación CUDA (solo si se compiló con CUDA)
// Funciones: barrido_planos, filtro_consistencia, retroproyectar,
// submuestreo_voxel, integrar_tsdf y extraer_superficie.
// Aquí se validan las formas de los arreglos NumPy y se convierten las
// matrices a las estructuras de comun.hpp. Durante el cálculo se libera el GIL.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstring>
#include <string>
#include <vector>

#include "nube/algoritmos.hpp"

namespace py = pybind11;
using namespace nube;

namespace {

template <typename T>
using Arreglo = py::array_t<T, py::array::c_style | py::array::forcecast>;

// Lanza ValueError si el arreglo no tiene la forma esperada (-1 = cualquiera).
template <typename T>
void exigir_forma(const Arreglo<T>& a, std::vector<py::ssize_t> forma, const char* nombre) {
    bool ok = a.ndim() == static_cast<py::ssize_t>(forma.size());
    for (std::size_t i = 0; ok && i < forma.size(); ++i)
        ok = forma[i] < 0 || a.shape(i) == forma[i];
    if (!ok) {
        std::string esperado = "(";
        for (auto f : forma) esperado += (f < 0 ? std::string("*") : std::to_string(f)) + ",";
        throw py::value_error(std::string("Forma inválida de '") + nombre + "', se esperaba " + esperado + ")");
    }
}

Mat3 a_mat3(const float* p) {
    Mat3 m;
    std::memcpy(m.m, p, sizeof(m.m));
    return m;
}

// Construye la cámara i a partir de los arreglos K (V,3,3), R (V,3,3) y t (V,3).
Camara a_camara(const float* K, const float* R, const float* t, std::size_t i) {
    const float* k = K + 9 * i;
    return Camara{k[0], k[4], k[2], k[5], a_mat3(R + 9 * i), Vec3{t[3 * i], t[3 * i + 1], t[3 * i + 2]}};
}

template <typename T>
py::array_t<T> a_numpy(const std::vector<T>& datos, py::ssize_t filas, py::ssize_t columnas) {
    py::array_t<T> salida({filas, columnas});
    if (!datos.empty()) std::memcpy(salida.mutable_data(), datos.data(), datos.size() * sizeof(T));
    return salida;
}

py::tuple a_tupla(const Puntos& p) {
    const auto n = static_cast<py::ssize_t>(p.cantidad());
    return py::make_tuple(a_numpy(p.xyz, n, 3), a_numpy(p.rgb, n, 3));
}

// Tabla de funciones de una implementación (CPU o CUDA).
struct Implementacion {
    decltype(&cpu::barrido_planos) barrido;
    decltype(&cpu::filtro_consistencia) consistencia;
    decltype(&cpu::retroproyectar) retroproyectar;
    decltype(&cpu::submuestreo_voxel) submuestreo;
    decltype(&cpu::integrar_tsdf) integrar;
    decltype(&cpu::extraer_superficie) extraer;
};

// Volumen cúbico a partir de su esquina mínima, el lado del vóxel y n.
Volumen a_volumen(const Arreglo<float>& origen, float tam_voxel, int n, float truncamiento) {
    exigir_forma(origen, {3}, "origen");
    if (!(tam_voxel > 0.0f) || n < 2) throw py::value_error("Tamaño de vóxel o resolución inválidos.");
    return Volumen{Vec3{origen.data()[0], origen.data()[1], origen.data()[2]}, tam_voxel, n, truncamiento};
}

void definir_funciones(py::module_& m, Implementacion impl) {
    m.def(
        "barrido_planos",
        [impl](Arreglo<float> ref, Arreglo<float> fuentes, Arreglo<float> M, Arreglo<float> b,
               float prof_min, float prof_max, int num_planos, int radio_ventana,
               int paso_ventana, int mejores_k) {
            exigir_forma(ref, {-1, -1}, "ref");
            const auto alto = ref.shape(0), ancho = ref.shape(1);
            exigir_forma(fuentes, {-1, alto, ancho}, "fuentes");
            const auto s = fuentes.shape(0);
            exigir_forma(M, {s, 3, 3}, "M");
            exigir_forma(b, {s, 3}, "b");
            if (!(0 < prof_min && prof_min < prof_max) || num_planos < 2)
                throw py::value_error("Rango de profundidad o número de planos inválido.");

            std::vector<Homografia> hs(s);
            for (py::ssize_t i = 0; i < s; ++i) {
                hs[i].M = a_mat3(M.data() + 9 * i);
                hs[i].b = Vec3{b.data()[3 * i], b.data()[3 * i + 1], b.data()[3 * i + 2]};
            }
            const ParametrosBarrido p{prof_min, prof_max, num_planos, radio_ventana, paso_ventana, mejores_k};
            py::array_t<float> prof({alto, ancho}), conf({alto, ancho});
            {
                py::gil_scoped_release sin_gil;
                impl.barrido(ref.data(), fuentes.data(), static_cast<int>(s), static_cast<int>(ancho),
                             static_cast<int>(alto), hs.data(), p, prof.mutable_data(), conf.mutable_data());
            }
            return py::make_tuple(prof, conf);
        },
        py::arg("ref"), py::arg("fuentes"), py::arg("M"), py::arg("b"), py::arg("prof_min"),
        py::arg("prof_max"), py::arg("num_planos") = 128, py::arg("radio_ventana") = 3,
        py::arg("paso_ventana") = 2, py::arg("mejores_k") = 2,
        "Estima (profundidad, confianza) de la vista de referencia por barrido de planos.");

    m.def(
        "filtro_consistencia",
        [impl](Arreglo<float> profs, Arreglo<float> K, Arreglo<float> R, Arreglo<float> t,
               Arreglo<int> vecinos, float umbral_px, float umbral_rel, int min_consistentes) {
            exigir_forma(profs, {-1, -1, -1}, "profs");
            const auto v = profs.shape(0), alto = profs.shape(1), ancho = profs.shape(2);
            exigir_forma(K, {v, 3, 3}, "K");
            exigir_forma(R, {v, 3, 3}, "R");
            exigir_forma(t, {v, 3}, "t");
            exigir_forma(vecinos, {v, -1}, "vecinos");
            std::vector<Camara> cams(v);
            for (py::ssize_t i = 0; i < v; ++i) cams[i] = a_camara(K.data(), R.data(), t.data(), i);
            py::array_t<std::uint8_t> mascara({v, alto, ancho});
            {
                py::gil_scoped_release sin_gil;
                impl.consistencia(profs.data(), static_cast<int>(v), static_cast<int>(ancho),
                                  static_cast<int>(alto), cams.data(), vecinos.data(),
                                  static_cast<int>(vecinos.shape(1)), umbral_px, umbral_rel,
                                  min_consistentes, mascara.mutable_data());
            }
            return mascara;
        },
        py::arg("profs"), py::arg("K"), py::arg("R"), py::arg("t"), py::arg("vecinos"),
        py::arg("umbral_px") = 1.0f, py::arg("umbral_rel") = 0.01f, py::arg("min_consistentes") = 2,
        "Devuelve una máscara uint8 (V,H,W) con los píxeles geométricamente consistentes.");

    m.def(
        "retroproyectar",
        [impl](Arreglo<float> prof, Arreglo<std::uint8_t> valido, Arreglo<std::uint8_t> color,
               Arreglo<float> K, Arreglo<float> R, Arreglo<float> t) {
            exigir_forma(prof, {-1, -1}, "prof");
            const auto alto = prof.shape(0), ancho = prof.shape(1);
            exigir_forma(valido, {alto, ancho}, "valido");
            exigir_forma(color, {alto, ancho, 3}, "color");
            exigir_forma(K, {3, 3}, "K");
            exigir_forma(R, {3, 3}, "R");
            exigir_forma(t, {3}, "t");
            const Camara cam = a_camara(K.data(), R.data(), t.data(), 0);
            Puntos p;
            {
                py::gil_scoped_release sin_gil;
                p = impl.retroproyectar(prof.data(), valido.data(), color.data(),
                                        static_cast<int>(ancho), static_cast<int>(alto), cam);
            }
            return a_tupla(p);
        },
        py::arg("prof"), py::arg("valido"), py::arg("color"), py::arg("K"), py::arg("R"), py::arg("t"),
        "Convierte un mapa de profundidad en puntos del mundo (xyz, rgb).");

    m.def(
        "submuestreo_voxel",
        [impl](Arreglo<float> xyz, Arreglo<std::uint8_t> rgb, float tam_voxel) {
            exigir_forma(xyz, {-1, 3}, "xyz");
            exigir_forma(rgb, {xyz.shape(0), 3}, "rgb");
            Puntos p;
            {
                py::gil_scoped_release sin_gil;
                p = impl.submuestreo(xyz.data(), rgb.data(), static_cast<std::size_t>(xyz.shape(0)), tam_voxel);
            }
            return a_tupla(p);
        },
        py::arg("xyz"), py::arg("rgb"), py::arg("tam_voxel"),
        "Deja un punto por vóxel promediando posición y color.");

    m.def(
        "integrar_tsdf",
        [impl](Arreglo<float> profs, Arreglo<std::uint8_t> colores, Arreglo<float> K, Arreglo<float> R,
               Arreglo<float> t, Arreglo<float> origen, float tam_voxel, int n, float truncamiento) {
            exigir_forma(profs, {-1, -1, -1}, "profs");
            const auto v = profs.shape(0), alto = profs.shape(1), ancho = profs.shape(2);
            exigir_forma(colores, {v, alto, ancho, 3}, "colores");
            exigir_forma(K, {v, 3, 3}, "K");
            exigir_forma(R, {v, 3, 3}, "R");
            exigir_forma(t, {v, 3}, "t");
            if (!(truncamiento > 0.0f)) throw py::value_error("El truncamiento debe ser positivo.");
            const Volumen vol = a_volumen(origen, tam_voxel, n, truncamiento);
            std::vector<Camara> cams(v);
            for (py::ssize_t i = 0; i < v; ++i) cams[i] = a_camara(K.data(), R.data(), t.data(), i);
            py::array_t<float> tsdf({n, n, n}), peso({n, n, n});
            py::array_t<std::uint8_t> color({n, n, n, 3});
            {
                py::gil_scoped_release sin_gil;
                impl.integrar(profs.data(), colores.data(), static_cast<int>(v), static_cast<int>(ancho),
                              static_cast<int>(alto), cams.data(), vol, tsdf.mutable_data(),
                              peso.mutable_data(), color.mutable_data());
            }
            return py::make_tuple(tsdf, peso, color);
        },
        py::arg("profs"), py::arg("colores"), py::arg("K"), py::arg("R"), py::arg("t"), py::arg("origen"),
        py::arg("tam_voxel"), py::arg("n"), py::arg("truncamiento"),
        "Fusiona mapas de profundidad en una TSDF. Devuelve (tsdf, peso, color) con forma (n,n,n[,3]) "
        "indexada [z, y, x].");

    m.def(
        "extraer_superficie",
        [impl](Arreglo<float> tsdf, Arreglo<float> peso, Arreglo<std::uint8_t> color, Arreglo<float> origen,
               float tam_voxel, float peso_min) {
            exigir_forma(tsdf, {-1, -1, -1}, "tsdf");
            const auto n = tsdf.shape(0);
            exigir_forma(tsdf, {n, n, n}, "tsdf");
            exigir_forma(peso, {n, n, n}, "peso");
            exigir_forma(color, {n, n, n, 3}, "color");
            const Volumen vol = a_volumen(origen, tam_voxel, static_cast<int>(n), 1.0f);
            Malla malla;
            {
                py::gil_scoped_release sin_gil;
                malla = impl.extraer(tsdf.data(), peso.data(), color.data(), vol, peso_min);
            }
            const auto nv = static_cast<py::ssize_t>(malla.vertices.size() / 3);
            const auto nc = static_cast<py::ssize_t>(malla.caras.size() / 3);
            return py::make_tuple(a_numpy(malla.vertices, nv, 3), a_numpy(malla.colores, nv, 3),
                                  a_numpy(malla.caras, nc, 3));
        },
        py::arg("tsdf"), py::arg("peso"), py::arg("color"), py::arg("origen"), py::arg("tam_voxel"),
        py::arg("peso_min") = 1.0f,
        "Malla de la superficie tsdf = 0 (Surface Nets): (vertices, colores, caras).");
}

}  // namespace

PYBIND11_MODULE(_nucleo, m) {
    m.doc() = "Núcleo C++/CUDA para generar nubes de puntos densas.";
    m.attr("MAX_FUENTES") = MAX_FUENTES;

    auto m_cpu = m.def_submodule("cpu", "Implementación en C++ (CPU).");
    definir_funciones(m_cpu, {&cpu::barrido_planos, &cpu::filtro_consistencia,
                              &cpu::retroproyectar, &cpu::submuestreo_voxel,
                              &cpu::integrar_tsdf, &cpu::extraer_superficie});

#ifdef NUBE_CON_CUDA
    m.attr("CUDA_COMPILADO") = true;
    auto m_cuda = m.def_submodule("cuda", "Implementación con kernels CUDA (GPU).");
    m_cuda.def("disponible", &cuda::disponible, "True si hay una GPU NVIDIA utilizable.");
    definir_funciones(m_cuda, {&cuda::barrido_planos, &cuda::filtro_consistencia,
                               &cuda::retroproyectar, &cuda::submuestreo_voxel,
                               &cuda::integrar_tsdf, &cuda::extraer_superficie});
#else
    m.attr("CUDA_COMPILADO") = false;
#endif
}
