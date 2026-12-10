add_executable(compare_backends compare_backends.cpp)
target_link_libraries(compare_backends PRIVATE potflow::core potflow_warnings)

add_executable(operator_throughput operator_throughput.cpp)
target_link_libraries(operator_throughput PRIVATE potflow::core potflow_warnings)
target_include_directories(operator_throughput PRIVATE ${PROJECT_SOURCE_DIR}/src)

add_executable(iterations iterations.cpp)
target_link_libraries(iterations PRIVATE potflow::core potflow_warnings)

add_executable(solve_times solve_times.cpp)
target_link_libraries(solve_times PRIVATE potflow::core potflow_warnings)

if(POTFLOW_METAL)
    target_compile_definitions(operator_throughput PRIVATE POTFLOW_HAVE_METAL=1)
endif()
if(POTFLOW_HAVE_CUDA)
    target_compile_definitions(operator_throughput PRIVATE POTFLOW_HAVE_CUDA=1)
endif()

add_executable(flow_times flow_times.cpp)
target_link_libraries(flow_times PRIVATE potflow::core potflow_warnings)

add_executable(gradient_times gradient_times.cpp)
target_link_libraries(gradient_times PRIVATE potflow::core potflow_warnings)
