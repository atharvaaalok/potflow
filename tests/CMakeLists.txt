include(FetchContent)
FetchContent_Declare(doctest
    URL https://github.com/doctest/doctest/archive/refs/tags/v2.4.12.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
FetchContent_MakeAvailable(doctest)

add_executable(potflow_tests
    main.cpp
    test_mesh.cpp
)
target_link_libraries(potflow_tests PRIVATE potflow::core doctest::doctest potflow_warnings)
add_test(NAME potflow_tests COMMAND potflow_tests)
