add_library(potflow_core STATIC
    core/geometry.cpp
    core/gmres.cpp
    core/mesh_io.cpp
    core/mesh_repair.cpp
    core/parallel.cpp
    core/reference_backend.cpp
    core/shapes.cpp
    core/solver.cpp
)
add_library(potflow::core ALIAS potflow_core)
target_include_directories(potflow_core
    PUBLIC ${PROJECT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(potflow_core PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(potflow_core PRIVATE potflow_warnings potflow_fast PUBLIC Threads::Threads)
