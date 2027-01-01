# SPDX-License-Identifier: MPL-2.0
cmake_minimum_required(VERSION 3.20)
project(rcd_hook LANGUAGES C CXX)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  message(FATAL_ERROR "The hook targets Linux x86-64. On Windows configure in WSL2.")
endif()
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR "Use an out-of-source build, e.g. cmake -S hook -B build/hook")
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_SKIP_RPATH ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/lib")
set(repo "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(stage "${repo}/.local")
set(RCD_CUDA_INCLUDE "${stage}/headers/nvidia/cuda_runtime/include" CACHE PATH "Directory containing CUDA 12.8 cuda.h")
set(RCD_DNN_INCLUDE "${stage}/dnnheaders" CACHE PATH "Optional cuDNN graph declarations")
set(RCD_AOT_ROOT "${stage}/aotriton" CACHE PATH "Optional AOTriton archive root")
set(RCD_TORCH_INCLUDE "${stage}/torch/include" CACHE PATH "Optional ATen headers")
find_package(Threads REQUIRED)

# Only the SONAMEs are needed to record DT_NEEDED. Never stage these empty
# libraries or add their directory to the loader's search path.
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/provider.c" CONTENT "/* Link placeholder only. */\n")
function(provider name)
  add_library(link_${name} SHARED EXCLUDE_FROM_ALL "${CMAKE_CURRENT_BINARY_DIR}/provider.c")
  set_target_properties(link_${name} PROPERTIES OUTPUT_NAME "${name}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/link-only")
endfunction()
provider(nvcuda)
provider(cublas)
provider(cudnn64_9)

function(hook target output)
  add_library(${target} SHARED ${ARGN})
  target_include_directories(${target} PRIVATE include)
  target_compile_options(${target} PRIVATE -O2 -Wall -Wextra -Werror)
  target_link_libraries(${target} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  set_target_properties(${target} PROPERTIES PREFIX "" SUFFIX "" OUTPUT_NAME "${output}" NO_SONAME ON)
endfunction()

option(RCD_BUILD_DRIVER "Build the CUDA driver shim and dispatch variants" ON)
if(RCD_BUILD_DRIVER)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_program(RCD_CLANG clang REQUIRED)
  if(NOT EXISTS "${RCD_CUDA_INCLUDE}/cuda.h")
    message(FATAL_ERROR "Set RCD_CUDA_INCLUDE to the 12.8 runtime header directory. See hook/README.md")
  endif()
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
  set(streams "${generated}/generated_streams.inc")
  add_custom_command(OUTPUT "${streams}"
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_api.py"
      --clang "${RCD_CLANG}" --header "${RCD_CUDA_INCLUDE}/cuda.h" --output "${streams}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_api.py" "${CMAKE_CURRENT_SOURCE_DIR}/tools/zluda_routes.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/zluda_routes.json" "${RCD_CUDA_INCLUDE}/cuda.h"
    VERBATIM)
  add_custom_target(generate_streams DEPENDS "${streams}")
  add_library(dispatch OBJECT src/driver/streams.c src/driver/pitched.c src/driver/hip_api.c
    src/driver/common.c src/driver/graph_nodes.c src/driver/tensor_map.c)
  add_dependencies(dispatch generate_streams)
  set_target_properties(dispatch PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(dispatch PRIVATE include "${generated}" "${RCD_CUDA_INCLUDE}")
  target_compile_options(dispatch PRIVATE -O2 -Wall -Wextra -Werror)

  function(driver target)
    hook(${target} libcuda.so.1 ${ARGN} src/driver/module.c src/driver/library.c)
    target_link_libraries(${target} PRIVATE dispatch link_nvcuda)
    target_link_options(${target} PRIVATE -Wl,-Bsymbolic-functions,--no-as-needed)
    if(NOT target STREQUAL "driver")
      set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/${target}")
    endif()
  endfunction()
  driver(driver)
  driver(deferred EXCLUDE_FROM_ALL src/driver/deferred.c)
  target_compile_definitions(deferred PRIVATE RCD_DEFERRED_TEST)
  driver(sm90 EXCLUDE_FROM_ALL src/experimental/sm90_probe.c)
  target_compile_definitions(sm90 PRIVATE RCD_SM90_PROBE)
endif()

hook(registration register.so src/driver/register.c)
set(RCD_CUPY_SOLVER_EXTENSION "" CACHE FILEPATH "CuPy CUDA 12 cusolver extension for the optional real SVD adapter")
if(RCD_CUPY_SOLVER_EXTENSION)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  provider(hipsolver)
  set_target_properties(link_hipsolver PROPERTIES SOVERSION 1)
  set(stubs "${CMAKE_CURRENT_BINARY_DIR}/solver_stubs.c")
  add_custom_command(OUTPUT "${stubs}"
    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/solver_stubs.py"
            "${RCD_CUPY_SOLVER_EXTENSION}" "${stubs}"
    DEPENDS tools/solver_stubs.py "${RCD_CUPY_SOLVER_EXTENSION}" VERBATIM)
  hook(cupy_solver libcusolver.so.11 EXCLUDE_FROM_ALL src/solver/solver.c "${stubs}")
  set_target_properties(cupy_solver PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/cupy"
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/solver/exports.map")
  target_link_options(cupy_solver PRIVATE -Wl,-soname,libcusolver.so.11,--no-as-needed
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/solver/exports.map")
  target_link_libraries(cupy_solver PRIVATE link_hipsolver)
endif()
hook(blas libcublas.so.12 src/blas/blas.c)
if(RCD_BUILD_DRIVER)
  hook(software_texture texture.so src/experimental/texture.c)
else()
  hook(software_texture texture.so EXCLUDE_FROM_ALL src/experimental/texture.c)
endif()
# CUDA runtime wheels reference crt/host_defines.h from the NVCC wheel.
set(texture_headers "${RCD_CUDA_INCLUDE}")
if(NOT EXISTS "${RCD_CUDA_INCLUDE}/crt/host_defines.h")
  list(APPEND texture_headers "${RCD_CUDA_INCLUDE}/../../cuda_nvcc/include"
       "${stage}/linux/nvidia/cuda_nvcc/include")
endif()
target_include_directories(software_texture SYSTEM PRIVATE ${texture_headers})
hook(int8 int8.so EXCLUDE_FROM_ALL src/blas/int8.c)
hook(fft fft.so EXCLUDE_FROM_ALL src/fft/xt.c)
target_link_options(blas PRIVATE -Wl,-soname,libcublas.so.12,--no-as-needed)
target_link_libraries(blas PRIVATE link_cublas)
hook(dnn dnn.so src/dnn/dnn.c)
hook(dnn9 dnn9.so src/dnn/dnn.c src/dnn/pooling.c)
target_link_options(dnn9 PRIVATE -Wl,-soname,libcudnn.so.9,--no-as-needed)
target_link_libraries(dnn9 PRIVATE link_cudnn64_9)

# Optional integrations use headers staged by their individual WSL scripts.
hook(graph graph.so EXCLUDE_FROM_ALL src/dnn/graph.cpp src/dnn/attention.cpp)
target_include_directories(graph PRIVATE "${RCD_DNN_INCLUDE}")
hook(flash flash.so EXCLUDE_FROM_ALL src/attention/flash.cpp)
target_compile_definitions(flash PRIVATE __HIP_PLATFORM_AMD__)
target_include_directories(flash SYSTEM PRIVATE "${RCD_AOT_ROOT}/include")
target_link_libraries(flash PRIVATE "${RCD_AOT_ROOT}/lib/libaotriton_v2.so.0.15.0")
hook(torch_router torch-router.so EXCLUDE_FROM_ALL src/attention/torch_sdpa.cpp)
target_compile_definitions(torch_router PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
target_include_directories(torch_router SYSTEM PRIVATE "${RCD_TORCH_INCLUDE}")

option(RCD_TESTS "Build CPU-only ABI and lifecycle tests" OFF)
if(RCD_TESTS)
  enable_testing()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_library(fake_runtime SHARED tests/fake_runtime.c)
  set_target_properties(fake_runtime PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests")
  add_test(NAME registration_errors COMMAND "${CMAKE_COMMAND}" -E env
    "LD_PRELOAD=$<TARGET_FILE:registration>:$<TARGET_FILE:fake_runtime>"
    "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_launch_errors.py")
  add_library(fake_mi SHARED tests/fake_mi.c)
  hook(mi_test mi-test.so src/dnn/dnn.c)
  target_link_libraries(mi_test PRIVATE fake_mi)
  set_target_properties(fake_mi mi_test PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests")
  add_test(NAME mi_lifecycle COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_mi_reuse.py" "$<TARGET_FILE:mi_test>" "$<TARGET_FILE:fake_mi>")
  if(RCD_BUILD_DRIVER)
    add_library(texture_runtime SHARED tests/texture_runtime.c)
    target_include_directories(texture_runtime SYSTEM PRIVATE ${texture_headers})
    set_target_properties(texture_runtime PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests")
    add_executable(texture_memory tests/texture_memory.c)
    target_include_directories(texture_memory SYSTEM PRIVATE ${texture_headers})
    target_link_options(texture_memory PRIVATE -Wl,--no-as-needed)
    target_link_libraries(texture_memory PRIVATE software_texture texture_runtime)
    add_test(NAME texture_memory COMMAND texture_memory)
    set_tests_properties(texture_memory PROPERTIES ENVIRONMENT
      "LD_LIBRARY_PATH=${CMAKE_LIBRARY_OUTPUT_DIRECTORY}:${CMAKE_CURRENT_BINARY_DIR}/tests;LD_BIND_NOW=1")
    add_library(fake_cuda SHARED tests/fake_cuda.c)
    set_target_properties(fake_cuda PROPERTIES OUTPUT_NAME nvcuda
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests")
    target_compile_options(fake_cuda PRIVATE -fcf-protection=none)
    add_test(NAME hook_abi COMMAND "${Python3_EXECUTABLE}" -B
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_abi.py" "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
    add_test(NAME hook_common COMMAND "${Python3_EXECUTABLE}" -B
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_common.py"
      "$<TARGET_FILE:driver>" "${CMAKE_CURRENT_BINARY_DIR}/tests")
    set_tests_properties(hook_common PROPERTIES
      ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/tests")
  endif()
endif()
