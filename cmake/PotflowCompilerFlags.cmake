# Warnings and optimization flags shared by every potflow target.
#
# potflow_warnings: an interface target that adds the warning set.
# potflow_fast: an interface target for the hot numerical code. It allows contraction into FMA and
# turns off errno for math functions, but keeps IEEE semantics otherwise: the kernels handle their
# own special cases and must not have NaN or infinity checks folded away.

add_library(potflow_warnings INTERFACE)
if(MSVC)
    target_compile_options(potflow_warnings INTERFACE /W4 /permissive-)
else()
    target_compile_options(potflow_warnings INTERFACE
        -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion
        -Wnon-virtual-dtor -Wold-style-cast -Wcast-align -Woverloaded-virtual)
endif()

add_library(potflow_fast INTERFACE)
if(NOT MSVC)
    target_compile_options(potflow_fast INTERFACE -ffp-contract=fast -fno-math-errno)
    if(POTFLOW_NATIVE)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64" AND APPLE)
            target_compile_options(potflow_fast INTERFACE -mcpu=native)
        else()
            target_compile_options(potflow_fast INTERFACE -march=native)
        endif()
    endif()
endif()
