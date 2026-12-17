# Compilación del núcleo C++/CUDA como módulo de Python (nube._nucleo).
# scikit-build-core llama a este archivo al ejecutar `uv pip install -e .`.
cmake_minimum_required(VERSION 3.20...4.4)
project(nube LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# NUBE_CUDA=OFF fuerza una compilación solo CPU.
option(NUBE_CUDA "Compilar los kernels CUDA si hay compilador nvcc" ON)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)

set(FUENTES nucleo/src/enlaces.cpp nucleo/src/cpu/algoritmos_cpu.cpp nucleo/src/cpu/malla_cpu.cpp)

if(NUBE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
endif()

if(NUBE_CUDA AND CMAKE_CUDA_COMPILER)
  # "native" compila para la GPU instalada. Debe fijarse antes de enable_language;
  # puede cambiarse, p. ej. -DCMAKE_CUDA_ARCHITECTURES=86
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  list(APPEND FUENTES nucleo/src/cuda/algoritmos_cuda.cu nucleo/src/cuda/malla_cuda.cu)
  message(STATUS "Núcleo: con CUDA (${CMAKE_CUDA_ARCHITECTURES})")
else()
  message(STATUS "Núcleo: solo CPU")
endif()

pybind11_add_module(_nucleo ${FUENTES})
target_include_directories(_nucleo PRIVATE nucleo/include)
target_compile_options(_nucleo PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

if(OpenMP_CXX_FOUND)
  target_link_libraries(_nucleo PRIVATE OpenMP::OpenMP_CXX)
endif()
if(CMAKE_CUDA_COMPILER AND NUBE_CUDA)
  target_compile_definitions(_nucleo PRIVATE NUBE_CON_CUDA)
  set_target_properties(_nucleo PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endif()

install(TARGETS _nucleo LIBRARY DESTINATION nube)
