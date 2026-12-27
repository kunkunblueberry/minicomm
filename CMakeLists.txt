cmake_minimum_required(VERSION 3.24)
project(minicomm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
include(CTest)

function(minicomm_enforce_cage target)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
  target_include_directories(${target} BEFORE PRIVATE "${CMAKE_SOURCE_DIR}/cmake/forbid")

  get_target_property(_raw_srcs ${target} SOURCES)
  set(_srcs "")
  foreach(_s IN LISTS _raw_srcs)
    if(NOT _s MATCHES "^\\$<")
      get_filename_component(_abs "${_s}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
      list(APPEND _srcs "${_abs}")
    endif()
  endforeach()

  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/cmake/check_symbols.py"
            --source-root "${CMAKE_SOURCE_DIR}"
            --obj-dir "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/${target}.dir"
            --artifact "$<TARGET_FILE:${target}>"
            --sources ${_srcs}
    COMMENT "[iron-cage] Checking symbol whitelist for ${target}"
    VERBATIM)
endfunction()

set(_minicomm_lib_artifact
  "${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}minicomm${CMAKE_STATIC_LIBRARY_SUFFIX}")

add_custom_target(minicomm_struct_cage ALL
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/cmake/check_structs.py"
          --include-dir "${CMAKE_SOURCE_DIR}/include/minicomm"
          --artifact "${_minicomm_lib_artifact}"
  COMMENT "[iron-cage] Checking orthogonal POD struct invariants"
  VERBATIM)

add_library(minicomm STATIC
  src/bootstrap.cpp
  src/resources.cpp)
add_dependencies(minicomm minicomm_struct_cage)
target_include_directories(minicomm PUBLIC "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(minicomm PUBLIC CUDA::cudart CUDA::cuda_driver)
minicomm_enforce_cage(minicomm)
add_custom_command(TARGET minicomm POST_BUILD
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/cmake/check_structs.py"
          --include-dir "${CMAKE_SOURCE_DIR}/include/minicomm"
          --artifact "$<TARGET_FILE:minicomm>"
  COMMENT "[iron-cage] Verifying struct invariants for minicomm artifact"
  VERBATIM)

add_library(minicomm_wrap_hooks STATIC
  src/wrap_hooks.cpp)
target_include_directories(minicomm_wrap_hooks PRIVATE "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(minicomm_wrap_hooks PUBLIC minicomm)
minicomm_enforce_cage(minicomm_wrap_hooks)
target_link_options(minicomm_wrap_hooks INTERFACE
  "LINKER:--undefined=__wrap_cudaMalloc"
  "LINKER:--wrap=cudaMalloc"
  "LINKER:--wrap=cudaMallocAsync"
  "LINKER:--wrap=cudaHostAlloc"
  "LINKER:--wrap=cudaFree"
  "LINKER:--wrap=cudaFreeAsync"
  "LINKER:--wrap=cuMemAlloc_v2"
  "LINKER:--wrap=cuMemFree_v2"
  "LINKER:--wrap=cuMemCreate"
  "LINKER:--wrap=cuMemAddressReserve"
  "LINKER:--wrap=cuMemMap"
  "LINKER:--wrap=cuMemUnmap"
  "LINKER:--wrap=cudaMemcpy"
  "LINKER:--wrap=cudaMemcpyAsync"
  "LINKER:--wrap=cudaMemcpyAsync_ptsz"
  "LINKER:--wrap=cudaMemcpy2DAsync"
  "LINKER:--wrap=cudaMemcpy2DAsync_ptsz"
  "LINKER:--wrap=cudaMemset"
  "LINKER:--wrap=cudaMemset2D"
  "LINKER:--wrap=cudaMemset3D"
  "LINKER:--wrap=cudaStreamSynchronize"
  "LINKER:--wrap=cudaEventSynchronize"
  "LINKER:--wrap=cudaDeviceSynchronize"
  "LINKER:--wrap=cuStreamSynchronize"
  "LINKER:--wrap=cuEventSynchronize"
  "LINKER:--wrap=cuCtxSynchronize"
  "LINKER:--wrap=socket"
  "LINKER:--wrap=pthread_create")

function(minicomm_add_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE minicomm_wrap_hooks)
  target_compile_options(${name} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
  target_include_directories(${name} BEFORE PRIVATE "${CMAKE_SOURCE_DIR}/cmake/forbid")
  add_test(NAME ${name} COMMAND ${name})
endfunction()

minicomm_add_test(test_smoke_vmm tests/test_smoke_vmm.cu)
minicomm_add_test(test_vmm_adversarial tests/test_vmm_adversarial.cu)
minicomm_add_test(test_p2p_signal tests/test_p2p_signal.cu)
minicomm_add_test(test_p2p_put tests/test_p2p_put.cu)
minicomm_add_test(test_p2p_get tests/test_p2p_get.cu)
minicomm_add_test(test_p2p_fused tests/test_p2p_fused.cu)
minicomm_add_test(test_channel_reuse tests/test_channel_reuse.cu)
minicomm_add_test(test_simple_graph tests/test_simple_graph.cu)
minicomm_add_test(test_ll_protocol tests/test_ll_protocol.cu)
minicomm_add_test(test_all_to_all tests/test_all_to_all.cu)
minicomm_add_test(test_direct_a2a tests/test_direct_a2a.cu)
minicomm_add_test(test_allreduce tests/test_allreduce.cu)
minicomm_add_test(test_rs_ag_2step tests/test_rs_ag_2step.cu)
minicomm_add_test(test_moe_meta tests/test_moe_meta.cu)
minicomm_add_test(test_moe_dispatch tests/test_moe_dispatch.cu)
minicomm_add_test(test_moe_combine tests/test_moe_combine.cu)

find_path(NCCL_INCLUDE_DIR nccl.h)
find_library(NCCL_LIBRARY nccl)
if(NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
  add_executable(bench_vs_nccl tests/bench_vs_nccl.cu)
  target_include_directories(bench_vs_nccl PRIVATE "${NCCL_INCLUDE_DIR}")
  target_link_libraries(bench_vs_nccl PRIVATE minicomm "${NCCL_LIBRARY}")
  target_compile_options(bench_vs_nccl PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)

  add_executable(bench_comm_gemm_overlap tests/bench_comm_gemm_overlap.cu)
  target_include_directories(bench_comm_gemm_overlap PRIVATE "${NCCL_INCLUDE_DIR}")
  target_link_libraries(bench_comm_gemm_overlap PRIVATE minicomm "${NCCL_LIBRARY}" CUDA::cublas)
  target_compile_options(bench_comm_gemm_overlap PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)

  add_executable(bench_allreduce_vs_nccl tests/bench_allreduce_vs_nccl.cu)
  target_include_directories(bench_allreduce_vs_nccl PRIVATE "${NCCL_INCLUDE_DIR}")
  target_link_libraries(bench_allreduce_vs_nccl PRIVATE minicomm "${NCCL_LIBRARY}")
  target_compile_options(bench_allreduce_vs_nccl PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Werror>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>)
endif()

set(_cage_cuda_inc_args "")
foreach(_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
  list(APPEND _cage_cuda_inc_args "--cuda-include" "${_inc}")
endforeach()

add_test(NAME iron_cage_negative_tests
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/cage/verify_neg.py"
          --source-root "${CMAKE_SOURCE_DIR}"
          --cxx "${CMAKE_CXX_COMPILER}"
          ${_cage_cuda_inc_args})
