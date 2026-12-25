cmake_minimum_required(VERSION 3.20)
project(ramsey_hj_vdw_cpp_accel LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ACCEL_NATIVE_ARCH "Enable -march=native host SIMD tuning (disable for portable CI binaries)" ON)

find_package(OpenMP REQUIRED)

find_path(CADICAL_INCLUDE_DIR NAMES cadical/tracer.hpp PATHS /usr/include /usr/local/include)
find_library(CADICAL_LIBRARY NAMES cadical PATHS /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/lib)

set(ACCEL_HAS_CADICAL OFF)
if(CADICAL_INCLUDE_DIR AND CADICAL_LIBRARY)
    set(ACCEL_HAS_CADICAL ON)
    message(STATUS "Found CaDiCaL 2.x: ${CADICAL_INCLUDE_DIR} / ${CADICAL_LIBRARY}")
else()
    message(STATUS "CaDiCaL 2.x headers/library not found; building standalone verifier & library")
endif()

include(CheckCXXCompilerFlag)
set(ACCEL_OPT_FLAGS "")
if(MSVC)
    list(APPEND ACCEL_OPT_FLAGS /O2 /arch:AVX2)
else()
    list(APPEND ACCEL_OPT_FLAGS -O3 -Wall -Wextra)
    if(ACCEL_NATIVE_ARCH)
        check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
        if(HAS_MARCH_NATIVE)
            list(APPEND ACCEL_OPT_FLAGS -march=native)
        endif()
    endif()
endif()

add_library(ramsey_accel STATIC
    src/exact_arith.cpp
    src/sos_farkas_cert.cpp
    src/simd_bitsearch.cpp
    src/cuda_ptx_driver.cpp
    src/sat_sym_bdrup.cpp
    src/sdp_admm_rounder.cpp
)

target_include_directories(ramsey_accel PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(ramsey_accel PUBLIC ${ACCEL_OPT_FLAGS})
target_link_libraries(ramsey_accel PUBLIC OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})

if(ACCEL_HAS_CADICAL)
    target_compile_definitions(ramsey_accel PUBLIC ACCEL_HAVE_CADICAL=1)
    target_include_directories(ramsey_accel PUBLIC ${CADICAL_INCLUDE_DIR})
    target_link_libraries(ramsey_accel PUBLIC ${CADICAL_LIBRARY})
else()
    target_compile_definitions(ramsey_accel PUBLIC ACCEL_HAVE_CADICAL=0)
endif()

add_executable(accel_cli apps/accel_cli.cpp)
target_link_libraries(accel_cli PRIVATE ramsey_accel)

add_executable(frontier_campaigns apps/frontier_campaigns.cpp)
target_link_libraries(frontier_campaigns PRIVATE ramsey_accel)

add_executable(research_push_v2 apps/research_push_v2.cpp)
target_link_libraries(research_push_v2 PRIVATE ramsey_accel)

add_executable(research_push_v3 apps/research_push_v3.cpp)
target_link_libraries(research_push_v3 PRIVATE ramsey_accel)

add_executable(research_push_v4 apps/research_push_v4.cpp)
target_link_libraries(research_push_v4 PRIVATE ramsey_accel)

add_executable(bench_cpp_suite benchmarks/bench_cpp_suite.cpp)
target_link_libraries(bench_cpp_suite PRIVATE ramsey_accel)

enable_testing()
add_executable(test_all_pillars tests/test_all_pillars.cpp)
target_link_libraries(test_all_pillars PRIVATE ramsey_accel)
add_test(NAME test_all_pillars COMMAND test_all_pillars WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
