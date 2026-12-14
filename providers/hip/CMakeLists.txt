cmake_minimum_required(VERSION 3.21)

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    # Packaging may override this list for a narrower deployment. These cover
    # representative GCN 5, RDNA2, RDNA3 and RDNA4 generations.
    set(CMAKE_HIP_ARCHITECTURES gfx900 gfx1030 gfx1100 gfx1200)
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

add_library(keysearcher_gpu_hip SHARED
    provider.cpp
    kernel.hip
    "${KEYSEARCHER_SOURCE_DIR}/src/gpu/fibre_schedule.cpp"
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
    add_executable(keysearcher_hip_provider_tests
        provider_tests.cpp
        "${KEYSEARCHER_SOURCE_DIR}/src/gpu/fibre_schedule.cpp"
    )
    target_compile_features(keysearcher_hip_provider_tests PRIVATE cxx_std_17)
    target_include_directories(keysearcher_hip_provider_tests PRIVATE
        "${KEYSEARCHER_SOURCE_DIR}/include"
        "${KEYSEARCHER_SOURCE_DIR}/src"
    )
    target_compile_options(keysearcher_hip_provider_tests PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror
    )
    target_link_libraries(keysearcher_hip_provider_tests PRIVATE ${CMAKE_DL_LIBS})
    add_test(NAME keysearcher_hip_provider
        COMMAND keysearcher_hip_provider_tests
                $<TARGET_FILE:keysearcher_gpu_hip>)
endif()
