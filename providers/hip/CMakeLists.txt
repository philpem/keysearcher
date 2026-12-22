cmake_minimum_required(VERSION 3.21)

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    # Family-generic code objects retain broad compatibility. Exact objects
    # let the compiler use target-specific features for common supported
    # discrete Radeon families: gfx1030 (RX 6800/6900), gfx1100 (RX 7900),
    # gfx1101 (RX 7700/7800), gfx1102 (RX 7600), gfx1200 (RX 9060), and
    # gfx1201 (RX 9070). Packaging may override this list for a deliberately
    # narrower deployment.
    set(CMAKE_HIP_ARCHITECTURES
        gfx9-generic
        gfx10-1-generic
        gfx10-3-generic
        gfx11-generic
        gfx12-generic
        gfx1030
        gfx1100
        gfx1101
        gfx1102
        gfx1200
        gfx1201
    )
endif()

project(keysearcher_hip_provider LANGUAGES CXX HIP)

set(KEYSEARCHER_SOURCE_DIR "" CACHE PATH
    "Root of the keysearcher source checkout")
if(NOT IS_ABSOLUTE "${KEYSEARCHER_SOURCE_DIR}" OR
        NOT EXISTS "${KEYSEARCHER_SOURCE_DIR}/include/keysearcher/gpu_provider.h")
    message(FATAL_ERROR
        "KEYSEARCHER_SOURCE_DIR must name the keysearcher source checkout")
endif()

find_library(KEYSEARCHER_HIP_RUNTIME amdhip64
    PATHS "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib"
    NO_DEFAULT_PATH
    REQUIRED
)

set(KEYSEARCHER_HIP_BUILD_ID "" CACHE STRING
    "Source revision recorded in the HIP configuration fingerprint")
if(KEYSEARCHER_HIP_BUILD_ID STREQUAL "")
    execute_process(
        COMMAND git rev-parse --short=12 HEAD
        WORKING_DIRECTORY "${KEYSEARCHER_SOURCE_DIR}"
        OUTPUT_VARIABLE KEYSEARCHER_HIP_BUILD_ID
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(KEYSEARCHER_HIP_BUILD_ID STREQUAL "")
        set(KEYSEARCHER_HIP_BUILD_ID source)
    endif()
endif()
string(LENGTH "${KEYSEARCHER_HIP_BUILD_ID}" KEYSEARCHER_HIP_BUILD_ID_LENGTH)
if(NOT KEYSEARCHER_HIP_BUILD_ID STREQUAL "source" AND
        (NOT KEYSEARCHER_HIP_BUILD_ID MATCHES "^[0-9a-f]+$" OR
         KEYSEARCHER_HIP_BUILD_ID_LENGTH LESS 12 OR
         KEYSEARCHER_HIP_BUILD_ID_LENGTH GREATER 64))
    message(FATAL_ERROR "KEYSEARCHER_HIP_BUILD_ID is malformed")
endif()

add_library(keysearcher_gpu_hip SHARED
    build_identity.cpp
    provider.cpp
    kernel.hip
    "${KEYSEARCHER_SOURCE_DIR}/src/gpu/fibre_schedule.cpp"
    "${KEYSEARCHER_SOURCE_DIR}/src/gpu/linux_hwmon_telemetry.cpp"
    "${KEYSEARCHER_SOURCE_DIR}/src/cmd05.cpp"
    "${KEYSEARCHER_SOURCE_DIR}/src/nlf.cpp"
)
target_compile_features(keysearcher_gpu_hip PRIVATE cxx_std_17)
set_target_properties(keysearcher_gpu_hip PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    HIP_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LINKER_LANGUAGE CXX
    OUTPUT_NAME keysearcher_gpu_hip
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN/amd"
)
target_include_directories(keysearcher_gpu_hip PRIVATE
    "${KEYSEARCHER_SOURCE_DIR}/include"
    "${KEYSEARCHER_SOURCE_DIR}/src"
    "${CMAKE_HIP_COMPILER_ROCM_ROOT}/include"
)
target_compile_definitions(keysearcher_gpu_hip PRIVATE
    __HIP_PLATFORM_AMD__=1
)
set_property(SOURCE build_identity.cpp PROPERTY COMPILE_DEFINITIONS
    KEYSEARCHER_HIP_PROVIDER_BUILD="${KEYSEARCHER_HIP_BUILD_ID}"
)
target_compile_options(keysearcher_gpu_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wsign-conversion;-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Wall;-Wextra;-Wpedantic;-Wconversion;-Wsign-conversion;-Werror>
)
target_link_options(keysearcher_gpu_hip PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
)
target_link_libraries(keysearcher_gpu_hip PRIVATE
    "${KEYSEARCHER_HIP_RUNTIME}"
)
include(CTest)
if(BUILD_TESTING)
    add_executable(keysearcher_hip_build_identity_tests
        tests/build_identity_tests.cpp
        build_identity.cpp
    )
    target_compile_features(keysearcher_hip_build_identity_tests PRIVATE
        cxx_std_17)
    target_include_directories(keysearcher_hip_build_identity_tests PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}")
    target_compile_options(keysearcher_hip_build_identity_tests PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror
    )

    add_executable(keysearcher_hip_provider_tests
        provider_tests.cpp
        "${KEYSEARCHER_SOURCE_DIR}/tests/gpu_kernel_smoke.cpp"
        "${KEYSEARCHER_SOURCE_DIR}/src/gpu/fibre_schedule.cpp"
        "${KEYSEARCHER_SOURCE_DIR}/src/cmd05.cpp"
        "${KEYSEARCHER_SOURCE_DIR}/src/nlf.cpp"
    )
    target_compile_features(keysearcher_hip_provider_tests PRIVATE cxx_std_17)
    target_include_directories(keysearcher_hip_provider_tests PRIVATE
        "${KEYSEARCHER_SOURCE_DIR}/include"
        "${KEYSEARCHER_SOURCE_DIR}/src"
        "${KEYSEARCHER_SOURCE_DIR}/tests"
    )
    target_compile_options(keysearcher_hip_provider_tests PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror
    )
    target_link_libraries(keysearcher_hip_provider_tests PRIVATE ${CMAKE_DL_LIBS})
    add_test(NAME keysearcher_hip_build_identity
        COMMAND keysearcher_hip_build_identity_tests
                "${KEYSEARCHER_HIP_BUILD_ID}")
    add_test(NAME keysearcher_hip_provider
        COMMAND keysearcher_hip_provider_tests
                $<TARGET_FILE:keysearcher_gpu_hip>)
endif()
