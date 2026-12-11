add_library(potflow_core STATIC
    backends/blocks.cpp
    backends/cpu/cpu_backend.cpp
    backends/panel_data.cpp
    backends/shape_terms.cpp
    backends/treecode.cpp
    core/geometry.cpp
    core/gmres.cpp
    core/kdtree.cpp
    core/mesh_io.cpp
    core/mesh_quality.cpp
    core/mesh_repair.cpp
    core/parallel.cpp
    core/preconditioner.cpp
    core/reference_backend.cpp
    core/shapes.cpp
    core/gradient.cpp
    core/solver.cpp
    core/symmetry.cpp
    core/trefftz.cpp
)
add_library(potflow::core ALIAS potflow_core)
target_compile_definitions(potflow_core PRIVATE POTFLOW_VERSION="${PROJECT_VERSION}")

# The CPU kernels, compiled once per instruction set and chosen at run time.
function(potflow_cpu_kernels isa width)
    set(target potflow_cpu_${isa})
    add_library(${target} OBJECT backends/cpu/cpu_kernels.cpp backends/cpu/cpu_adjoint.cpp
                backends/cpu/cpu_shape.cpp)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_compile_definitions(${target} PRIVATE POTFLOW_ISA=${isa} POTFLOW_WIDTH=${width})
    target_compile_options(${target} PRIVATE ${ARGN})
    target_link_libraries(${target} PRIVATE potflow_warnings potflow_fast)
    target_sources(potflow_core PRIVATE $<TARGET_OBJECTS:${target}>)
endfunction()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    potflow_cpu_kernels(generic 4)
    potflow_cpu_kernels(avx2 8 -mavx2 -mfma)
    potflow_cpu_kernels(avx512 16 -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma)
else()
    potflow_cpu_kernels(generic 4)
endif()
target_include_directories(potflow_core
    PUBLIC ${PROJECT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(potflow_core PUBLIC cxx_std_20)

# std::from_chars for doubles: Apple's C++ library has it only from macOS 26, so builds for older
# macOS read text meshes with strtod_l instead.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles([[
#include <charconv>
int main() { double x; const char s[] = "1.5"; return std::from_chars(s, s + 3, x).ptr != s + 3; }
]] POTFLOW_HAVE_FLOAT_FROM_CHARS)
if(POTFLOW_HAVE_FLOAT_FROM_CHARS)
    target_compile_definitions(potflow_core PRIVATE POTFLOW_HAVE_FLOAT_FROM_CHARS=1)
endif()
find_package(Threads REQUIRED)
target_link_libraries(potflow_core PRIVATE potflow_warnings potflow_fast PUBLIC Threads::Threads)

# The Metal backend: kernels compiled at run time from the shared headers.
if(POTFLOW_METAL)
    enable_language(OBJCXX)
    set(metal_inputs
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/prelude.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/vec.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/expansion.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/fastmath.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/ff.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/panel.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/dual.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/shape.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/metal/kernels.metal
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/metal/adjoint.metal
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/metal/shape.metal
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/metal/field.metal)
    set(metal_source ${CMAKE_CURRENT_BINARY_DIR}/generated/metal_source.inc)
    string(REPLACE ";" "|" metal_inputs_arg "${metal_inputs}")
    add_custom_command(OUTPUT ${metal_source}
        COMMAND ${CMAKE_COMMAND} -DOUTPUT=${metal_source} -DINPUTS=${metal_inputs_arg}
                -P ${PROJECT_SOURCE_DIR}/cmake/EmbedSources.cmake
        DEPENDS ${metal_inputs} ${PROJECT_SOURCE_DIR}/cmake/EmbedSources.cmake
        COMMENT "Embedding the Metal kernels"
        VERBATIM)
    target_sources(potflow_core PRIVATE backends/metal/metal_backend.mm ${metal_source})
    set_source_files_properties(backends/metal/metal_backend.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc"
        INCLUDE_DIRECTORIES ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_compile_definitions(potflow_core PRIVATE POTFLOW_HAVE_METAL=1)
    target_link_libraries(potflow_core PUBLIC "-framework Metal" "-framework Foundation")
endif()

# The CUDA backend: the kernels compiled here to a fat binary (PTX, and machine code for the GPUs in
# POTFLOW_CUDA_ARCHS), embedded, and loaded through the driver.
if(NOT APPLE AND NOT WIN32 AND NOT POTFLOW_CUDA STREQUAL "OFF")
    find_program(POTFLOW_NVCC nvcc HINTS ENV CUDA_PATH ENV CUDA_HOME PATH_SUFFIXES bin
                 PATHS /usr/local/cuda/bin)
    if(POTFLOW_NVCC)
        set(cuda_kernels ${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda/kernels.cu)
        set(cuda_image ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda_kernels.fatbin)
        set(cuda_inc ${CMAKE_CURRENT_BINARY_DIR}/generated/cuda_image.inc)
        file(GLOB kernel_headers ${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.hpp)
        separate_arguments(nvcc_flags UNIX_COMMAND "${POTFLOW_NVCC_FLAGS}")
        # compute_75 (Turing) PTX runs on every GPU CUDA still supports; the driver's compiler
        # tunes it for the GPU at hand.
        set(gencode -gencode arch=compute_75,code=compute_75)
        foreach(arch IN LISTS POTFLOW_CUDA_ARCHS)
            list(APPEND gencode -gencode arch=compute_${arch},code=sm_${arch})
        endforeach()
        add_custom_command(OUTPUT ${cuda_image}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/generated
            COMMAND ${POTFLOW_NVCC} -fatbin -std=c++17 -O3 ${gencode} ${nvcc_flags}
                    -I${CMAKE_CURRENT_SOURCE_DIR} ${cuda_kernels} -o ${cuda_image}
            DEPENDS ${cuda_kernels} ${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda/adjoint.cu
                    ${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda/shape.cu
                    ${CMAKE_CURRENT_SOURCE_DIR}/backends/cuda/field.cu ${kernel_headers}
            COMMENT "Compiling the CUDA kernels"
            VERBATIM)
        add_custom_command(OUTPUT ${cuda_inc}
            COMMAND ${CMAKE_COMMAND} -DOUTPUT=${cuda_inc} -DINPUT=${cuda_image}
                    -P ${PROJECT_SOURCE_DIR}/cmake/EmbedBinary.cmake
            DEPENDS ${cuda_image} ${PROJECT_SOURCE_DIR}/cmake/EmbedBinary.cmake
            VERBATIM)
        target_sources(potflow_core PRIVATE backends/cuda/cuda_backend.cpp ${cuda_inc})
        set_source_files_properties(backends/cuda/cuda_backend.cpp PROPERTIES
            INCLUDE_DIRECTORIES ${CMAKE_CURRENT_BINARY_DIR}/generated)
        target_compile_definitions(potflow_core PRIVATE POTFLOW_HAVE_CUDA=1)
        target_link_libraries(potflow_core PUBLIC ${CMAKE_DL_LIBS})
        set(POTFLOW_HAVE_CUDA ON PARENT_SCOPE)
        message(STATUS "potflow: CUDA backend on (${POTFLOW_NVCC})")
    elseif(POTFLOW_CUDA STREQUAL "ON")
        message(FATAL_ERROR "POTFLOW_CUDA=ON but nvcc was not found (set CUDA_PATH)")
    else()
        message(STATUS "potflow: CUDA backend off (no nvcc)")
    endif()
endif()
