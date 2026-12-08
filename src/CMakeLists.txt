add_library(potflow_core STATIC
    backends/cpu/cpu_backend.cpp
    backends/panel_data.cpp
    core/geometry.cpp
    core/gmres.cpp
    core/kdtree.cpp
    core/mesh_io.cpp
    core/mesh_repair.cpp
    core/parallel.cpp
    core/preconditioner.cpp
    core/reference_backend.cpp
    core/shapes.cpp
    core/solver.cpp
)
add_library(potflow::core ALIAS potflow_core)

# The CPU kernels, compiled once per instruction set and chosen at run time.
function(potflow_cpu_kernels isa width)
    set(target potflow_cpu_${isa})
    add_library(${target} OBJECT backends/cpu/cpu_kernels.cpp)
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
find_package(Threads REQUIRED)
target_link_libraries(potflow_core PRIVATE potflow_warnings potflow_fast PUBLIC Threads::Threads)
