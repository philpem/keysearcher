# SPDX-License-Identifier: GPL-3.0-or-later
# Standalone optional Intel provider build. Keeping this project below
# providers/ ensures the core client never discovers oneAPI at configure time.
cmake_minimum_required(VERSION 3.20)

project(keysearcher_sycl_provider VERSION 0.8.0 LANGUAGES CXX)

set(KEYSEARCHER_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../.." CACHE PATH
    "Path to the keysearcher source checkout")
get_filename_component(KEYSEARCHER_SOURCE_DIR "${KEYSEARCHER_SOURCE_DIR}"
    ABSOLUTE)
if(NOT EXISTS "${KEYSEARCHER_SOURCE_DIR}/include/keysearcher/gpu_provider.h")
    message(FATAL_ERROR
        "KEYSEARCHER_SOURCE_DIR does not identify a keysearcher checkout")
endif()

option(KEYSEARCHER_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)

set(KEYSEARCHER_SYCL_BUILD_ID "source" CACHE STRING
    "Source revision recorded in the SYCL configuration fingerprint")
string(LENGTH "${KEYSEARCHER_SYCL_BUILD_ID}" KEYSEARCHER_SYCL_BUILD_ID_LENGTH)
if(NOT KEYSEARCHER_SYCL_BUILD_ID STREQUAL "source" AND
        (NOT KEYSEARCHER_SYCL_BUILD_ID MATCHES "^[0-9a-f]+$" OR
         KEYSEARCHER_SYCL_BUILD_ID_LENGTH LESS 12 OR
         KEYSEARCHER_SYCL_BUILD_ID_LENGTH GREATER 64))
    message(FATAL_ERROR "KEYSEARCHER_SYCL_BUILD_ID is malformed")
endif()

find_library(LEVEL_ZERO_LOADER ze_loader REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

function(keysearcher_sycl_warnings target)
    target_compile_options(${target} PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
    )
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(${target} PRIVATE -Werror)
    endif()
endfunction()

add_library(keysearcher_sycl_support STATIC
    build_identity.cpp
    engine.cpp
    fingerprint.cpp
    result_validation.cpp
    "${KEYSEARCHER_SOURCE_DIR}/src/cmd05.cpp"
    "${KEYSEARCHER_SOURCE_DIR}/src/nlf.cpp"
    "${KEYSEARCHER_SOURCE_DIR}/src/gpu/fibre_schedule.cpp"
)
set_target_properties(keysearcher_sycl_support PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)
target_compile_features(keysearcher_sycl_support PUBLIC cxx_std_17)
target_include_directories(keysearcher_sycl_support
    PUBLIC
        "${CMAKE_CURRENT_LIST_DIR}"
        "${KEYSEARCHER_SOURCE_DIR}/include"
    PRIVATE
        "${KEYSEARCHER_SOURCE_DIR}/src"
)
target_compile_options(keysearcher_sycl_support PRIVATE -fsycl)
set_property(SOURCE build_identity.cpp PROPERTY COMPILE_DEFINITIONS
    KEYSEARCHER_SYCL_PROVIDER_BUILD="${KEYSEARCHER_SYCL_BUILD_ID}"
)
# Keep diagnostic alternatives in separate device images. The production path
# then JIT-compiles only its selected kernel instead of paying startup cost for
# experiments which campaign work never launches.
target_link_options(keysearcher_sycl_support PUBLIC
    -fsycl
    -fsycl-device-code-split=per_kernel
)
target_link_libraries(keysearcher_sycl_support PUBLIC "${LEVEL_ZERO_LOADER}")
keysearcher_sycl_warnings(keysearcher_sycl_support)

add_library(keysearcher_gpu_sycl SHARED provider.cpp)
set_target_properties(keysearcher_gpu_sycl PROPERTIES
    OUTPUT_NAME keysearcher_gpu_sycl
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    BUILD_RPATH "$ORIGIN/intel"
    INSTALL_RPATH "$ORIGIN/intel"
    BUILD_WITH_INSTALL_RPATH YES
    LINK_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/provider.exports"
)
target_compile_features(keysearcher_gpu_sycl PRIVATE cxx_std_17)
target_include_directories(keysearcher_gpu_sycl PRIVATE
    "${KEYSEARCHER_SOURCE_DIR}/include"
)
target_compile_options(keysearcher_gpu_sycl PRIVATE -fsycl)
target_link_options(keysearcher_gpu_sycl PRIVATE
    -fsycl
    "LINKER:--version-script=${CMAKE_CURRENT_LIST_DIR}/provider.exports"
)
target_link_libraries(keysearcher_gpu_sycl PRIVATE keysearcher_sycl_support)
keysearcher_sycl_warnings(keysearcher_gpu_sycl)

include(CTest)
if(BUILD_TESTING)
    add_executable(keysearcher_sycl_fingerprint_tests
        tests/fingerprint_tests.cpp
        build_identity.cpp
        fingerprint.cpp
    )
    target_compile_features(keysearcher_sycl_fingerprint_tests PRIVATE cxx_std_17)
    target_include_directories(keysearcher_sycl_fingerprint_tests PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}")
    keysearcher_sycl_warnings(keysearcher_sycl_fingerprint_tests)

    add_executable(keysearcher_sycl_result_validation_tests
        tests/result_validation_tests.cpp
        result_validation.cpp
        "${KEYSEARCHER_SOURCE_DIR}/src/cmd05.cpp"
        "${KEYSEARCHER_SOURCE_DIR}/src/nlf.cpp"
    )
    target_compile_features(keysearcher_sycl_result_validation_tests PRIVATE
        cxx_std_17)
    target_include_directories(keysearcher_sycl_result_validation_tests PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}"
        "${KEYSEARCHER_SOURCE_DIR}/include"
        "${KEYSEARCHER_SOURCE_DIR}/src"
    )
    keysearcher_sycl_warnings(keysearcher_sycl_result_validation_tests)

    add_executable(keysearcher_sycl_provider_abi_tests
        tests/provider_abi_tests.cpp)
    target_compile_features(keysearcher_sycl_provider_abi_tests PRIVATE cxx_std_17)
    target_include_directories(keysearcher_sycl_provider_abi_tests PRIVATE
        "${KEYSEARCHER_SOURCE_DIR}/include")
    target_link_libraries(keysearcher_sycl_provider_abi_tests PRIVATE dl)
    keysearcher_sycl_warnings(keysearcher_sycl_provider_abi_tests)

    add_executable(keysearcher_sycl_performance_variant_tests
        tests/performance_variant_tests.cpp)
    target_compile_features(keysearcher_sycl_performance_variant_tests PRIVATE
        cxx_std_17)
    target_include_directories(keysearcher_sycl_performance_variant_tests PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}"
        "${KEYSEARCHER_SOURCE_DIR}/include")
    target_compile_options(keysearcher_sycl_performance_variant_tests PRIVATE
        -fsycl)
    target_link_options(keysearcher_sycl_performance_variant_tests PRIVATE
        -fsycl)
    target_link_libraries(keysearcher_sycl_performance_variant_tests PRIVATE
        keysearcher_sycl_support)
    keysearcher_sycl_warnings(keysearcher_sycl_performance_variant_tests)

    add_executable(keysearcher_sycl_kernel_smoke_tests
        tests/kernel_smoke_tests.cpp
        "${KEYSEARCHER_SOURCE_DIR}/tests/gpu_kernel_smoke.cpp"
    )
    target_compile_features(keysearcher_sycl_kernel_smoke_tests PRIVATE
        cxx_std_17)
    target_include_directories(keysearcher_sycl_kernel_smoke_tests PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}"
        "${KEYSEARCHER_SOURCE_DIR}/include"
        "${KEYSEARCHER_SOURCE_DIR}/tests"
    )
    target_compile_options(keysearcher_sycl_kernel_smoke_tests PRIVATE -fsycl)
    target_link_options(keysearcher_sycl_kernel_smoke_tests PRIVATE -fsycl)
    target_link_libraries(keysearcher_sycl_kernel_smoke_tests PRIVATE
        keysearcher_sycl_support)
    keysearcher_sycl_warnings(keysearcher_sycl_kernel_smoke_tests)

    add_test(NAME keysearcher_sycl_fingerprint
        COMMAND keysearcher_sycl_fingerprint_tests
                "${KEYSEARCHER_SYCL_BUILD_ID}")
    add_test(NAME keysearcher_sycl_result_validation
        COMMAND keysearcher_sycl_result_validation_tests)
    add_test(NAME keysearcher_sycl_provider_abi
        COMMAND keysearcher_sycl_provider_abi_tests
            "$<TARGET_FILE:keysearcher_gpu_sycl>")
    add_test(NAME keysearcher_sycl_performance_variants
        COMMAND keysearcher_sycl_performance_variant_tests)
    add_test(NAME keysearcher_sycl_kernel_smoke
        COMMAND keysearcher_sycl_kernel_smoke_tests)
    set_tests_properties(keysearcher_sycl_kernel_smoke PROPERTIES
        SKIP_RETURN_CODE 77)
    add_test(NAME keysearcher_sycl_provider_elf
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_LIST_DIR}/check_provider_elf.py"
            "$<TARGET_FILE:keysearcher_gpu_sycl>")
endif()
