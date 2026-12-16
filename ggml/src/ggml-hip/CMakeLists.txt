if (NOT EXISTS $ENV{ROCM_PATH})
    if (NOT EXISTS /opt/rocm)
        set(ROCM_PATH /usr)
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
else()
    set(ROCM_PATH $ENV{ROCM_PATH})
endif()

list(APPEND CMAKE_PREFIX_PATH  ${ROCM_PATH})
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib64/cmake")

if (NOT DEFINED CMAKE_HIP_FLAGS_DEBUG)
    set(CMAKE_HIP_FLAGS_DEBUG "-g -O2")
endif()

# CMake on Windows doesn't support the HIP language yet
if (WIN32)
    set(CXX_IS_HIPCC TRUE)
else()
    string(REGEX MATCH "hipcc(\.bat)?$" CXX_IS_HIPCC "${CMAKE_CXX_COMPILER}")
endif()

if (CXX_IS_HIPCC)
    if (LINUX)
        if (NOT ${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
            message(WARNING "Only LLVM is supported for HIP, hint: CXX=/opt/rocm/llvm/bin/clang++")
        endif()

        message(WARNING "Setting hipcc as the C++ compiler is legacy behavior."
                " Prefer setting the HIP compiler directly. See README for details.")
    endif()
else()
    # Forward (AMD)GPU_TARGETS to CMAKE_HIP_ARCHITECTURES.
    if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if(GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    cmake_minimum_required(VERSION 3.21)
    enable_language(HIP)
endif()

find_package(hip     REQUIRED)
find_package(hipblas REQUIRED)
find_package(rocblas REQUIRED)

if (GGML_HIP_RCCL)
    find_package(rccl REQUIRED)
endif()

if (${hip_VERSION} VERSION_LESS 6.1)
    message(FATAL_ERROR "At least ROCM/HIP V6.1 is required")
endif()

message(STATUS "HIP and hipBLAS found")

file(GLOB   GGML_HEADERS_ROCM "../ggml-cuda/*.cuh")
list(APPEND GGML_HEADERS_ROCM "../../include/ggml-cuda.h")

file(GLOB   GGML_SOURCES_ROCM "../ggml-cuda/*.cu")
file(GLOB   SRCS "../ggml-cuda/template-instances/fattn-tile*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/fattn-mma*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/mmq*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/mmf*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})

ggml_cuda_fattn_vec_instances(${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda SRCS)
list(APPEND GGML_SOURCES_ROCM ${SRCS})

ggml_add_backend_library(ggml-hip
                         ${GGML_HEADERS_ROCM}
                         ${GGML_SOURCES_ROCM}
                        )

# TODO: do not use CUDA definitions for HIP
if (NOT GGML_BACKEND_DL)
    target_compile_definitions(ggml PUBLIC GGML_USE_CUDA)
endif()

add_compile_definitions(GGML_USE_HIP)

if (GGML_CUDA_FORCE_MMQ)
    add_compile_definitions(GGML_CUDA_FORCE_MMQ)
endif()

if (GGML_CUDA_FORCE_CUBLAS)
    add_compile_definitions(GGML_CUDA_FORCE_CUBLAS)
endif()

if (GGML_CUDA_NO_PEER_COPY)
    add_compile_definitions(GGML_CUDA_NO_PEER_COPY)
endif()

if (GGML_HIP_GRAPHS)
    add_compile_definitions(GGML_HIP_GRAPHS)
endif()

if (GGML_HIP_NO_VMM)
    add_compile_definitions(GGML_HIP_NO_VMM)
endif()

if (NOT GGML_HIP_MMQ_MFMA)
    add_compile_definitions(GGML_HIP_NO_MMQ_MFMA)
endif()

if (GGML_HIP_RCCL)
    add_compile_definitions(GGML_USE_NCCL) # RCCL has the same interface as NCCL.
endif()

if (GGML_HIP_EXPORT_METRICS)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Rpass-analysis=kernel-resource-usage --save-temps")
endif()

# PaoAI (Mini-spec AT, roadmap § 6l-E.19.35): A4 compiles the matrix attention files (fattn-mma*.cu) in CU mode, so a block's waves share one
# L0 cache and the compiler leaves out the cache flushes after the barriers; A1 compiles the attention rescale vote. Each is a
# CMake option, on by default; off gives today's build. PaoAI engine (MIT).
option(GGML_HIP_FA_CUMODE       "PaoAI: compile the matrix attention files in CU mode"        ON)
option(GGML_HIP_FA_RESCALE_VOTE "PaoAI: skip the attention rescale by exactly 1.0 (64 columns)" ON)
if (GGML_HIP_FA_CUMODE)
    file(GLOB PAOAI_FA_MMA_SRCS "../ggml-cuda/template-instances/fattn-mma*.cu")
    set_source_files_properties(${PAOAI_FA_MMA_SRCS} PROPERTIES COMPILE_OPTIONS "-mcumode")
endif()
if (GGML_HIP_FA_RESCALE_VOTE)
    add_compile_definitions(GGML_PAOAI_FA_RESCALE_VOTE)
endif()

if (NOT GGML_CUDA_FA)
    add_compile_definitions(GGML_CUDA_NO_FA)
endif()

if (CXX_IS_HIPCC)
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE CXX)
    if (WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        # CMake on Windows doesn't support the HIP language yet.
        # Therefore we workaround debug build's failure on HIP backend this way.
        set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES COMPILE_FLAGS "-O2 -g")
    endif()
    target_link_libraries(ggml-hip PRIVATE hip::device)
else()
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE HIP)
endif()

if (GGML_STATIC)
    message(FATAL_ERROR "Static linking not supported for HIP/ROCm")
endif()

if (GGML_HIP_RCCL)
    target_link_libraries(ggml-hip PRIVATE ggml-base roc::rccl)
endif()

target_link_libraries(ggml-hip PRIVATE ggml-base hip::host roc::rocblas roc::hipblas)

# PaoAI (E2 part E): the NPU hook (spec-e2.md r1 section 3 E). Copyright (c) 2026 PaoAI. SPDX-License-Identifier: MIT.
# SPDX-License-Identifier: MIT. Own code. OFF (the default) gives engine-main's build unchanged.
# ON adds the hook's host code (paoai-npu.cpp), the XRT runner (e1_npu.cpp) and the GPU kernels (e1_gpu.hip, e1_conv.hip,
# paoai-npu-k.hip), all compiled by the HIP compiler as E1's hipcc did (g++ cannot read e1_gpu_core.h's device
# intrinsics), links libxrt_coreutil.so.2 and libuuid.so.1, and puts the XRT folder in ggml-hip's rpath.
# The runtime switch is PAOAI_NPU=1 (anything else: the engine is today's engine).
option(GGML_PAO_NPU "PaoAI: dense matmuls on the XDNA2 NPU through XRT (E2 hook; runtime switch PAOAI_NPU=1)" OFF)
if (GGML_PAO_NPU)
    set(PAO_NPU_XRT_INC  "" CACHE PATH     "PaoAI: XRT 2.27 public headers (ns4/p1/xrt-include)")
    set(PAO_NPU_XRT_GEN  "" CACHE PATH     "PaoAI: XRT generated headers (ns4/p1/xrt-include-gen)")
    set(PAO_NPU_SHIM     "" CACHE PATH     "PaoAI: uuid header shim (ns4/p1/shim)")
    set(PAO_NPU_XRT_LIB  "/opt/xilinx/xrt/lib64/libxrt_coreutil.so.2" CACHE FILEPATH "PaoAI: libxrt_coreutil")
    set(PAO_NPU_UUID_LIB "/usr/lib64/libuuid.so.1" CACHE FILEPATH "PaoAI: libuuid")
    foreach(p PAO_NPU_XRT_INC PAO_NPU_XRT_GEN PAO_NPU_SHIM PAO_NPU_XRT_LIB PAO_NPU_UUID_LIB)
        if (NOT EXISTS "${${p}}")
            message(FATAL_ERROR "GGML_PAO_NPU: ${p} = '${${p}}' does not exist")
        endif()
    endforeach()
    set(PAO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda)
    set(PAO_SRCS ${PAO_DIR}/paoai-npu.cpp ${PAO_DIR}/e1_npu.cpp ${PAO_DIR}/e1_gpu.hip ${PAO_DIR}/e1_conv.hip
                 ${PAO_DIR}/paoai-npu-k.hip)
    target_sources(ggml-hip PRIVATE ${PAO_SRCS})
    set_source_files_properties(${PAO_SRCS} PROPERTIES LANGUAGE HIP)
    set_source_files_properties(${PAO_DIR}/paoai-npu.cpp ${PAO_DIR}/e1_npu.cpp PROPERTIES
                                INCLUDE_DIRECTORIES "${PAO_NPU_XRT_INC};${PAO_NPU_XRT_GEN};${PAO_NPU_SHIM}")
    target_compile_definitions(ggml-hip PRIVATE GGML_PAO_NPU)
    target_link_libraries(ggml-hip PRIVATE ${PAO_NPU_XRT_LIB} ${PAO_NPU_UUID_LIB})
    get_filename_component(PAO_XRT_DIR ${PAO_NPU_XRT_LIB} DIRECTORY)
    set_property(TARGET ggml-hip APPEND PROPERTY BUILD_RPATH ${PAO_XRT_DIR})
    set_property(TARGET ggml-hip APPEND PROPERTY INSTALL_RPATH ${PAO_XRT_DIR})
    message(STATUS "PaoAI NPU hook: ON (${PAO_NPU_XRT_LIB})")
endif()
