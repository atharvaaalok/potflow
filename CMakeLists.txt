cmake_minimum_required(VERSION 3.26)

project(potflow VERSION 0.1.0 DESCRIPTION "Fast 3D potential-flow solver" LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

option(POTFLOW_BUILD_TESTS "Build the C++ tests" ${PROJECT_IS_TOP_LEVEL})
option(POTFLOW_BUILD_BENCH "Build the benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(POTFLOW_BUILD_PYTHON "Build the Python extension module" OFF)
option(POTFLOW_NATIVE "Tune the CPU code for this machine only (-march=native)" OFF)

if(APPLE)
    option(POTFLOW_METAL "Build the Metal (Apple GPU) backend" ON)
else()
    set(POTFLOW_METAL OFF)
endif()
# CUDA: the kernels are compiled to PTX with nvcc at build time; at run time the library opens the
# NVIDIA driver if there is one, so the build runs everywhere. AUTO builds it when nvcc is found.
set(POTFLOW_CUDA AUTO CACHE STRING "Build the CUDA (NVIDIA GPU) backend: ON, OFF or AUTO")
set_property(CACHE POTFLOW_CUDA PROPERTY STRINGS AUTO ON OFF)
set(POTFLOW_NVCC_FLAGS "" CACHE STRING "Extra nvcc flags, e.g. -ccbin=/usr/bin/g++")
# Machine code ahead of time for these GPU architectures (e.g. 75;80;86;89;90): those then load at
# once, others compile the kernels' PTX at first use (the driver caches it).
set(POTFLOW_CUDA_ARCHS "" CACHE STRING "GPU architectures to compile the CUDA kernels for")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(PotflowCompilerFlags)

add_subdirectory(src)

if(POTFLOW_BUILD_PYTHON)
    add_subdirectory(python)
endif()

if(POTFLOW_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(POTFLOW_BUILD_BENCH)
    add_subdirectory(bench)
endif()
