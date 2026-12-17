// memoria.cuh
// Utilidades CUDA: comprobación de errores y un búfer de dispositivo con RAII
// (la memoria se libera sola al salir del ámbito, incluso si hay excepciones).
#pragma once

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace nube::cuda {

// Convierte un código de error de CUDA en una excepción de C++.
inline void comprobar(cudaError_t codigo, const char* donde) {
    if (codigo != cudaSuccess)
        throw std::runtime_error(std::string("CUDA (") + donde + "): " + cudaGetErrorString(codigo));
}

#define NUBE_CUDA(llamada) ::nube::cuda::comprobar((llamada), #llamada)

// Comprueba el lanzamiento y la ejecución del último kernel.
inline void comprobar_kernel(const char* nombre) {
    comprobar(cudaGetLastError(), nombre);
    comprobar(cudaDeviceSynchronize(), nombre);
}

// Arreglo en memoria de la GPU. No se puede copiar, solo mover.
template <typename T>
class Bufer {
public:
    explicit Bufer(std::size_t n = 0) : n_(n) {
        if (n_) NUBE_CUDA(cudaMalloc(&ptr_, n_ * sizeof(T)));
    }
    // Reserva y copia n elementos desde el host.
    Bufer(const T* host, std::size_t n) : Bufer(n) { subir(host); }
    ~Bufer() { cudaFree(ptr_); }

    Bufer(const Bufer&) = delete;
    Bufer& operator=(const Bufer&) = delete;
    Bufer(Bufer&& o) noexcept : ptr_(o.ptr_), n_(o.n_) { o.ptr_ = nullptr; o.n_ = 0; }

    void subir(const T* host) {
        if (n_) NUBE_CUDA(cudaMemcpy(ptr_, host, n_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    void bajar(T* host, std::size_t n) const {
        if (n) NUBE_CUDA(cudaMemcpy(host, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void bajar(T* host) const { bajar(host, n_); }

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    std::size_t size() const { return n_; }

private:
    T* ptr_ = nullptr;
    std::size_t n_ = 0;
};

// Número de bloques necesarios para cubrir n hilos.
inline unsigned bloques(std::size_t n, unsigned hilos) {
    return static_cast<unsigned>((n + hilos - 1) / hilos);
}

// Suma prefija exclusiva de banderas 0/1: posicion[i] = cuántos marcados hay antes de i.
// Devuelve el total de marcados. Permite que cada hilo escriba su resultado en
// una posición fija sin operaciones atómicas (y en un orden determinista).
inline std::size_t prefijos(Bufer<unsigned>& bandera, Bufer<unsigned>& posicion) {
    const std::size_t n = bandera.size();
    if (n == 0) return 0;
    thrust::device_ptr<unsigned> b(bandera.get()), p(posicion.get());
    thrust::exclusive_scan(b, b + n, p);
    unsigned ultima_pos = 0, ultima_bandera = 0;
    NUBE_CUDA(cudaMemcpy(&ultima_pos, posicion.get() + n - 1, sizeof(unsigned), cudaMemcpyDeviceToHost));
    NUBE_CUDA(cudaMemcpy(&ultima_bandera, bandera.get() + n - 1, sizeof(unsigned), cudaMemcpyDeviceToHost));
    return static_cast<std::size_t>(ultima_pos) + ultima_bandera;
}

}  // namespace nube::cuda
