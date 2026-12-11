include(FetchContent)
FetchContent_Declare(doctest
    URL https://github.com/doctest/doctest/archive/refs/tags/v2.4.12.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
FetchContent_MakeAvailable(doctest)

add_executable(potflow_tests
    main.cpp
    test_kernels.cpp
    test_solver.cpp
    test_mesh.cpp
    test_backends.cpp
    test_kdtree.cpp
    test_blocks.cpp
    test_wakes.cpp
    test_sheets.cpp
    test_compressible.cpp
    test_symmetry.cpp
    test_gradient.cpp
    test_reproducibility.cpp
)
target_link_libraries(potflow_tests PRIVATE potflow::core doctest::doctest potflow_warnings)
target_include_directories(potflow_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(potflow_tests PRIVATE
    POTFLOW_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
if(POTFLOW_METAL)
    target_compile_definitions(potflow_tests PRIVATE POTFLOW_HAVE_METAL=1)
endif()
if(POTFLOW_HAVE_CUDA)
    target_compile_definitions(potflow_tests PRIVATE POTFLOW_HAVE_CUDA=1)
endif()
add_test(NAME potflow_tests COMMAND potflow_tests)
