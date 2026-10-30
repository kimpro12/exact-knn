cmake_minimum_required(VERSION 3.18)
project(gpu_exact_knn LANGUAGES CXX)

option(KNN_ENABLE_CUDA "Build the CUDA implementations (V1 distances, V2 full GPU)" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(KNN_ENABLE_CUDA)
  # No hardcoded architecture: build for the GPU(s) present unless the user overrides it,
  # e.g. -DCMAKE_CUDA_ARCHITECTURES=86.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75 86)
    endif()
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(KNN_GPU_SOURCES src/cuda_distances.cu src/cuda_topk.cu src/cuda_opt.cu src/cuda_resident.cu)
else()
  # CPU-only build: GPU entry points throw (never fake results); GPU tests SKIP.
  set(KNN_GPU_SOURCES src/gpu_unavailable.cpp)
endif()

find_package(Threads REQUIRED)

# The batched CPU counterpart (resident scenario) gets the host's vector ISA, like the CUDA code
# gets the device's architecture; V0 keeps the default flags as specified.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native KNN_HAS_MARCH_NATIVE)
if(KNN_HAS_MARCH_NATIVE)
  set_source_files_properties(src/cpu_batch.cpp PROPERTIES COMPILE_OPTIONS -march=native)
endif()

add_library(knn_core STATIC
  src/cpu_knn.cpp
  src/cpu_knn_mt.cpp
  src/cpu_batch.cpp
  src/gpu_v1_wrapper.cpp
  ${KNN_GPU_SOURCES})
target_include_directories(knn_core PUBLIC include src)
target_link_libraries(knn_core PUBLIC Threads::Threads)
if(MSVC)
  target_compile_options(knn_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
  target_compile_options(knn_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
endif()

# Correctness suite + benchmark harness, shared by knn_bench and the CTest executable.
add_library(knn_eval STATIC tests/test_correctness.cpp bench/benchmark.cpp bench/resident_bench.cpp)
target_include_directories(knn_eval PUBLIC tests bench)
target_link_libraries(knn_eval PUBLIC knn_core)
target_compile_definitions(knn_eval PRIVATE KNN_BUILD_TYPE="${CMAKE_BUILD_TYPE}")

add_executable(knn_bench src/main.cpp)
target_link_libraries(knn_bench PRIVATE knn_eval)

add_executable(test_correctness tests/test_main.cpp)
target_link_libraries(test_correctness PRIVATE knn_eval)

enable_testing()
add_test(NAME correctness COMMAND test_correctness)
