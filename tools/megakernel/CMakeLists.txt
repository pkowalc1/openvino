# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME ov_megakernel_compiler)
set(GPU_PLUGIN_DIR "${OpenVINO_SOURCE_DIR}/src/plugins/intel_gpu")

# MegaKernel is an internal op of the GPU plugin, which recognizes it by type info, so the tool builds its own copy.
add_executable(${TARGET_NAME} main.cpp "${GPU_PLUGIN_DIR}/src/plugin/transformations/op/megakernel.cpp")
target_include_directories(${TARGET_NAME} PRIVATE
    "${GPU_PLUGIN_DIR}/include"
    $<TARGET_PROPERTY:rapidjson,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(${TARGET_NAME} PRIVATE openvino::runtime)
add_dependencies(${TARGET_NAME} openvino_intel_gpu_plugin)
