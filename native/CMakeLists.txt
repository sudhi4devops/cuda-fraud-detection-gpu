cmake_minimum_required(VERSION 3.24)
project(fraud_scoring LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(FRAUD_ENABLE_CUDA "Build the CUDA library" OFF)

add_library(fraud_cpu SHARED src/fraud_cpu.cpp)
target_include_directories(fraud_cpu PUBLIC include)
target_compile_options(fraud_cpu PRIVATE -O3 -Wall -Wextra -Werror)

add_executable(test_cpu tests/test_cpu.cpp)
target_link_libraries(test_cpu PRIVATE fraud_cpu)
enable_testing()
add_test(NAME native_cpu COMMAND test_cpu)

if(FRAUD_ENABLE_CUDA)
  enable_language(CUDA)
  # T4 (sm_75, AKS NCasT4_v3), A100 (sm_80), A10 (sm_86), H100 (sm_90)
  set(CMAKE_CUDA_ARCHITECTURES 75 80 86 90)
  add_library(fraud_gpu SHARED src/fraud_gpu.cu)
  target_include_directories(fraud_gpu PUBLIC include)
  target_compile_options(fraud_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3 -Xcompiler=-Wall>)
endif()
