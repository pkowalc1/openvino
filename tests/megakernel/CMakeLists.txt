if(ENABLE_TESTS AND ENABLE_GPU_MEGAKERNEL AND TARGET openvino_intel_gpu_plugin)
    set(MEGAKERNEL_TEST_PACKAGE_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/megakernel_test_packages/megakernel_test_lib")
    add_subdirectory(megakernel_test_lib)

    add_executable(ov_megakernel_integration_test "${CMAKE_CURRENT_LIST_DIR}/mk_ov_integration_test.cpp")
    target_compile_definitions(ov_megakernel_integration_test PRIVATE
        MEGAKERNEL_TEST_PACKAGE_DIR="${MEGAKERNEL_TEST_PACKAGE_DIR}"
        MEGAKERNEL_COMPILER="$<TARGET_FILE:ov_megakernel_compiler>")
    target_link_libraries(ov_megakernel_integration_test PRIVATE openvino::runtime gtest_main)
    add_dependencies(ov_megakernel_integration_test openvino_intel_gpu_plugin megakernel_test_lib ov_megakernel_compiler)
    add_test(NAME ov_megakernel_integration_test COMMAND ov_megakernel_integration_test)
endif()