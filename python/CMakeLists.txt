find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module
             OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# STABLE_ABI: one wheel serves every CPython from 3.12 (older ones get a wheel each).
nanobind_add_module(_core NB_STATIC STABLE_ABI LTO src/bindings.cpp)
target_link_libraries(_core PRIVATE potflow::core)
target_compile_definitions(_core PRIVATE POTFLOW_VERSION="${PROJECT_VERSION}")

install(TARGETS _core LIBRARY DESTINATION potflow)
