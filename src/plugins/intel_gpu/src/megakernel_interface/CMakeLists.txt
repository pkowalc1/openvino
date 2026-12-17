option(ENABLE_GPU_MEGAKERNEL
    "Let the GPU plugin run megakernel packages compiled by ov_megakernel_compiler (Linux, OpenCL)" OFF)

set(MEGAKERNEL_BACKEND_SOURCES "")
set(MEGAKERNEL_GRAPH_COMPILE_DEFINITIONS "")
set(MEGAKERNEL_LINK_LIBRARIES "")

if(ENABLE_GPU_MEGAKERNEL)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "ENABLE_GPU_MEGAKERNEL is supported on Linux only")
    endif()
    if(NOT GPU_RT_TYPE MATCHES "^(OCL|COMBINED)$")
        message(FATAL_ERROR "ENABLE_GPU_MEGAKERNEL requires an OpenCL GPU stack")
    endif()

    if(OV_GPU_RT STREQUAL "OCL")
        set(MEGAKERNEL_BACKEND_SOURCES "${MAIN_DIR}/src/graph/impls/ocl_v2/megakernel/megakernel.cpp")
        set(MEGAKERNEL_GRAPH_COMPILE_DEFINITIONS OV_GPU_MEGAKERNEL_IMPL_LINKED)
        set(MEGAKERNEL_LINK_LIBRARIES ${CMAKE_DL_LIBS})
    endif()
endif()

foreach(variable IN ITEMS MEGAKERNEL_BACKEND_SOURCES MEGAKERNEL_GRAPH_COMPILE_DEFINITIONS MEGAKERNEL_LINK_LIBRARIES)
    set(${variable} "${${variable}}" PARENT_SCOPE)
endforeach()