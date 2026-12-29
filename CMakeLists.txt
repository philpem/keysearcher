cmake_minimum_required(VERSION 3.20)

project(keysearcher VERSION 0.8.4 LANGUAGES CXX)

include(cmake/BuildIdentity.cmake)

# vcpkg requires a literal manifest version, but the CMake project remains the
# authoritative release version. Reject drift before it reaches package
# metadata or a tagged Windows build.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/vcpkg.json" KEYSEARCHER_VCPKG_MANIFEST)
string(JSON KEYSEARCHER_VCPKG_VERSION GET
    "${KEYSEARCHER_VCPKG_MANIFEST}" version-string)
if(NOT "${KEYSEARCHER_VCPKG_VERSION}" STREQUAL "${PROJECT_VERSION}")
    message(FATAL_ERROR
        "vcpkg.json version ${KEYSEARCHER_VCPKG_VERSION} does not match "
        "project version ${PROJECT_VERSION}")
endif()

# Builds configured before revision-qualified identity stored the derived
# defaults in these cache entries. That legacy pair is not an explicit user
# override; discard it once so an existing build directory adopts the current
# project version and checkout revision. Reapplying either -D override after
# this migration remains authoritative.
if(DEFINED CACHE{KEYSEARCHER_VERSION} AND
        DEFINED CACHE{KEYSEARCHER_SOURCE_REVISION} AND
        "$CACHE{KEYSEARCHER_VERSION}" STREQUAL "0.8.0" AND
        "$CACHE{KEYSEARCHER_SOURCE_REVISION}" STREQUAL "unknown")
    unset(KEYSEARCHER_VERSION CACHE)
    unset(KEYSEARCHER_SOURCE_REVISION CACHE)
endif()

set(KEYSEARCHER_SOURCE_REVISION "" CACHE STRING
    "Source revision override; empty detects Git checkout or archive identity")
if(KEYSEARCHER_SOURCE_REVISION STREQUAL "")
    keysearcher_resolve_source_revision(
        KEYSEARCHER_SOURCE_REVISION "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
string(LENGTH "${KEYSEARCHER_SOURCE_REVISION}"
    KEYSEARCHER_SOURCE_REVISION_LENGTH)
if(NOT KEYSEARCHER_SOURCE_REVISION STREQUAL "unknown" AND
        (NOT KEYSEARCHER_SOURCE_REVISION MATCHES "^[0-9a-f]+$" OR
         (NOT KEYSEARCHER_SOURCE_REVISION_LENGTH EQUAL 40 AND
          NOT KEYSEARCHER_SOURCE_REVISION_LENGTH EQUAL 64)))
    message(FATAL_ERROR
        "KEYSEARCHER_SOURCE_REVISION must be unknown or a Git object ID")
endif()

set(KEYSEARCHER_VERSION "" CACHE STRING
    "Worker version override; empty appends the detected source revision")
keysearcher_resolve_worker_version(
    KEYSEARCHER_VERSION "${PROJECT_VERSION}" "${KEYSEARCHER_VERSION}"
    "${KEYSEARCHER_SOURCE_REVISION}")
if(NOT KEYSEARCHER_VERSION MATCHES
        "^[0-9]+\\.[0-9]+\\.[0-9]+([.-][0-9A-Za-z][0-9A-Za-z.-]*)?(\\+[0-9A-Za-z][0-9A-Za-z.-]*)?$")
    message(FATAL_ERROR
        "KEYSEARCHER_VERSION must be a version such as 0.8.4, 0.8.4-beta.1, or 0.8.4+g<revision>")
endif()

if(WIN32)
    # Keep Windows SDK min/max macros out of portable C++ and reduce the header
    # surface pulled in by the operating-system service implementations.
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC AND VCPKG_TARGET_TRIPLET MATCHES "-static$")
    # vcpkg static triplets build curl and SQLite against the static MSVC
    # runtime. Use the same runtime for project targets to avoid mixing heaps
    # and conflicting default libraries in the release executable.
    set(CMAKE_MSVC_RUNTIME_LIBRARY
        "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Release packaging reads this generated file so the executable and software
# bill of materials cannot acquire independently maintained version strings.
file(WRITE "${CMAKE_BINARY_DIR}/keysearcher-version.txt"
    "${KEYSEARCHER_VERSION}\n")

find_package(Threads REQUIRED)

option(KEYSEARCHER_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(KEYSEARCHER_ENABLE_SANITIZERS "Enable address and undefined behavior checks" OFF)
option(KEYSEARCHER_BUILD_WORKER "Build the HTTP worker executable" ON)
option(KEYSEARCHER_BUILD_CUDA "Build the CUDA worker backend and diagnostic" OFF)
option(KEYSEARCHER_BUILD_METAL "Build the Apple Metal GPU backend" OFF)
if(KEYSEARCHER_BUILD_METAL AND
        NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    message(FATAL_ERROR "KEYSEARCHER_BUILD_METAL requires macOS")
endif()
if(WIN32)
    set(KEYSEARCHER_FPGA_DEFAULT OFF)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(KEYSEARCHER_FPGA_DEFAULT ON)
else()
    set(KEYSEARCHER_FPGA_DEFAULT OFF)
endif()
option(KEYSEARCHER_BUILD_FPGA "Build the Linux FPGA UART worker backend"
    ${KEYSEARCHER_FPGA_DEFAULT})
option(KEYSEARCHER_STATIC_RUNTIME_DEPS
    "Prefer static worker dependencies for the core release ELF" OFF)
if(KEYSEARCHER_STATIC_RUNTIME_DEPS AND
        NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR
        "KEYSEARCHER_STATIC_RUNTIME_DEPS is a Linux release option")
endif()

# Instrument every C++ translation unit from the directory level. Maintaining
# target-by-target sanitizer lists silently left production libraries outside
# the sanitizer job whenever a component was added.
if(KEYSEARCHER_ENABLE_SANITIZERS AND NOT MSVC)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>"
        "$<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>"
    )
    add_link_options(
        "$<$<LINK_LANGUAGE:CXX>:-fsanitize=address,undefined>"
    )
endif()

if(MSVC AND KEYSEARCHER_WARNINGS_AS_ERRORS)
    add_link_options(/WX)
endif()

if(KEYSEARCHER_BUILD_CUDA)
    find_package(CUDAToolkit REQUIRED)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "KEYSEARCHER_BUILD_CUDA requires the CUDA toolkit")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
    if(WIN32 AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
        # Windows packages are single executables. Static cudart keeps startup
        # independent of a Toolkit DLL while CUDA availability remains a
        # runtime discovery result during GPU enumeration.
        set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
    endif()
    enable_language(CUDA)
endif()

if(KEYSEARCHER_BUILD_METAL)
    enable_language(OBJCXX)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    find_program(KEYSEARCHER_XCRUN_EXECUTABLE xcrun REQUIRED)
    if(CMAKE_OSX_DEPLOYMENT_TARGET)
        set(KEYSEARCHER_METAL_DEPLOYMENT_TARGET
            "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    else()
        set(KEYSEARCHER_METAL_DEPLOYMENT_TARGET "13.0")
    endif()
    set(KEYSEARCHER_METAL_BUILD_DIRECTORY
        "${CMAKE_CURRENT_BINARY_DIR}/generated/metal")
    set(KEYSEARCHER_METAL_AIR
        "${KEYSEARCHER_METAL_BUILD_DIRECTORY}/keysearcher.air")
    set(KEYSEARCHER_METAL_LIBRARY
        "${KEYSEARCHER_METAL_BUILD_DIRECTORY}/keysearcher.metallib")
    set(KEYSEARCHER_METAL_EMBEDDED_SOURCE
        "${KEYSEARCHER_METAL_BUILD_DIRECTORY}/embedded_library.cpp")

    # Compile the shared bitsliced core through Apple's offline toolchain. The
    # provider embeds this library later; keeping shader compilation as an
    # explicit build edge gives CPU-only builds no Xcode Metal dependency.
    add_custom_command(
        OUTPUT "${KEYSEARCHER_METAL_AIR}"
        COMMAND ${CMAKE_COMMAND} -E make_directory
                "${KEYSEARCHER_METAL_BUILD_DIRECTORY}"
        COMMAND "${KEYSEARCHER_XCRUN_EXECUTABLE}" -sdk macosx metal
                -std=metal3.0
                -O2
                -mmacosx-version-min=${KEYSEARCHER_METAL_DEPLOYMENT_TARGET}
                -I "${CMAKE_CURRENT_SOURCE_DIR}/src"
                -c "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernel.metal"
                -o "${KEYSEARCHER_METAL_AIR}"
        DEPENDS
            src/metal/kernel.metal
            src/metal/first_round.hpp
            src/metal/ternary.hpp
            src/gpu/bitslice_core.hpp
            src/gpu/bitslice_sbox_networks.inc
            src/gpu/bitslice_composite_sbox_networks.inc
            src/gpu/fibre_work.hpp
            src/gpu/first_round_device.hpp
            src/gpu/portable_ternary.hpp
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${KEYSEARCHER_METAL_LIBRARY}"
        COMMAND "${KEYSEARCHER_XCRUN_EXECUTABLE}" -sdk macosx metallib
                "${KEYSEARCHER_METAL_AIR}"
                -o "${KEYSEARCHER_METAL_LIBRARY}"
        DEPENDS "${KEYSEARCHER_METAL_AIR}"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${KEYSEARCHER_METAL_EMBEDDED_SOURCE}"
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.py"
                "${KEYSEARCHER_METAL_LIBRARY}"
                "${KEYSEARCHER_METAL_EMBEDDED_SOURCE}"
        DEPENDS
            "${KEYSEARCHER_METAL_LIBRARY}"
            cmake/embed_binary.py
        VERBATIM
    )
    add_custom_target(keysearcher_metal_library ALL
        DEPENDS "${KEYSEARCHER_METAL_EMBEDDED_SOURCE}")
endif()

function(keysearcher_enable_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/W4>
        )
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/WX>
            )
        endif()
    else()
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-Wall>
            $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
            $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
            $<$<COMPILE_LANGUAGE:CXX>:-Wconversion>
            $<$<COMPILE_LANGUAGE:CXX>:-Wsign-conversion>
        )
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-Werror>
            )
        endif()
    endif()
endfunction()

if(WIN32)
    add_library(keysearcher_platform STATIC
        src/platform_windows.cpp
        src/windows_security.cpp
    )
    target_link_libraries(keysearcher_platform PUBLIC bcrypt advapi32)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(keysearcher_platform STATIC src/platform_posix.cpp)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    add_library(keysearcher_platform STATIC src/platform_macos.cpp)
endif()
if(TARGET keysearcher_platform)
    target_compile_features(keysearcher_platform PUBLIC cxx_std_17)
    target_include_directories(keysearcher_platform PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    keysearcher_enable_warnings(keysearcher_platform)
endif()

add_library(keysearcher_reference STATIC
    src/cmd05.cpp
    src/nlf.cpp
)
add_library(keysearcher::reference ALIAS keysearcher_reference)

add_library(keysearcher_backend_self_test STATIC
    src/backend_self_test.cpp
)
add_library(keysearcher::backend_self_test ALIAS keysearcher_backend_self_test)
target_compile_features(keysearcher_backend_self_test PUBLIC cxx_std_17)
target_include_directories(keysearcher_backend_self_test PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(keysearcher_backend_self_test PUBLIC
    keysearcher::reference
)
if(MSVC)
    target_compile_options(keysearcher_backend_self_test PRIVATE /W4)
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_backend_self_test PRIVATE /WX)
    endif()
else()
    target_compile_options(keysearcher_backend_self_test PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
    )
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_backend_self_test PRIVATE -Werror)
    endif()
endif()

add_library(keysearcher_self_test_report STATIC
    src/self_test_report.cpp
)
target_compile_features(keysearcher_self_test_report PUBLIC cxx_std_17)
target_include_directories(keysearcher_self_test_report PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(keysearcher_self_test_report PUBLIC
    keysearcher::backend_self_test
)
keysearcher_enable_warnings(keysearcher_self_test_report)

add_library(keysearcher_performance_log STATIC
    src/performance_log.cpp
)
target_compile_features(keysearcher_performance_log PUBLIC cxx_std_17)
target_include_directories(keysearcher_performance_log PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
keysearcher_enable_warnings(keysearcher_performance_log)

add_library(keysearcher_field_diagnostics STATIC
    src/field_diagnostics.cpp
)
target_compile_features(keysearcher_field_diagnostics PUBLIC cxx_std_17)
target_include_directories(keysearcher_field_diagnostics PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(keysearcher_field_diagnostics PUBLIC
    keysearcher::backend_self_test
)
keysearcher_enable_warnings(keysearcher_field_diagnostics)

add_library(keysearcher_cpu STATIC src/cpu_search.cpp)
add_library(keysearcher::cpu ALIAS keysearcher_cpu)
target_compile_features(keysearcher_cpu PUBLIC cxx_std_17)
target_include_directories(keysearcher_cpu PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(keysearcher_cpu PUBLIC
    keysearcher::reference
    Threads::Threads
)
if(TARGET keysearcher_platform)
    target_link_libraries(keysearcher_cpu PUBLIC keysearcher_platform)
    target_compile_definitions(keysearcher_cpu PRIVATE
        KEYSEARCHER_HAVE_PLATFORM=1)
endif()

add_library(keysearcher_gpu_provider_adapter STATIC
    src/gpu_duty_cycle.cpp
    src/gpu_provider_adapter.cpp
)
target_compile_features(keysearcher_gpu_provider_adapter PUBLIC cxx_std_17)
target_include_directories(keysearcher_gpu_provider_adapter
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(keysearcher_gpu_provider_adapter PUBLIC
    keysearcher::reference
)
if(TARGET keysearcher_platform)
    target_link_libraries(keysearcher_gpu_provider_adapter PUBLIC
        keysearcher_platform)
    target_compile_definitions(keysearcher_gpu_provider_adapter PRIVATE
        KEYSEARCHER_HAVE_PLATFORM=1)
endif()
if(MSVC)
    target_compile_options(keysearcher_gpu_provider_adapter PRIVATE /W4)
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_gpu_provider_adapter PRIVATE /WX)
    endif()
else()
    target_compile_options(keysearcher_gpu_provider_adapter PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
    )
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_gpu_provider_adapter PRIVATE -Werror)
    endif()
endif()

# Canonical work generation is shared by vendor GPU providers but remains a
# private implementation library rather than part of the provider ABI.
add_library(keysearcher_gpu_core STATIC
    src/gpu/fibre_schedule.cpp
)
target_compile_features(keysearcher_gpu_core PUBLIC cxx_std_17)
target_include_directories(keysearcher_gpu_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(keysearcher_gpu_core PUBLIC keysearcher::reference)
keysearcher_enable_warnings(keysearcher_gpu_core)

if(KEYSEARCHER_BUILD_METAL)
    add_library(keysearcher_metal STATIC
        src/metal/engine.mm
        src/metal/provider.cpp
        "${KEYSEARCHER_METAL_EMBEDDED_SOURCE}"
    )
    add_dependencies(keysearcher_metal keysearcher_metal_library)
    target_compile_features(keysearcher_metal PUBLIC cxx_std_17)
    target_include_directories(keysearcher_metal
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_options(keysearcher_metal PRIVATE
        "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>"
    )
    target_link_libraries(keysearcher_metal PUBLIC
        keysearcher::reference
        keysearcher_gpu_core
    )
    target_link_libraries(keysearcher_metal PRIVATE
        "-framework Foundation"
        "-framework Metal"
    )
    keysearcher_enable_warnings(keysearcher_metal)
endif()

# Optional vendor GPU implementations are shared objects loaded only on Linux.
# Keeping the loader separate means the core worker has no CUDA, HIP or SYCL
# runtime dependency when the corresponding provider is not installed.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(keysearcher_gpu_provider_loader STATIC
        src/gpu_provider_loader.cpp
    )
    target_compile_features(keysearcher_gpu_provider_loader PUBLIC cxx_std_17)
    target_include_directories(keysearcher_gpu_provider_loader
        PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_gpu_provider_loader PUBLIC
        keysearcher_gpu_provider_adapter
        ${CMAKE_DL_LIBS}
    )
    keysearcher_enable_warnings(keysearcher_gpu_provider_loader)
endif()

add_library(keysearcher_gpu_provider_registry STATIC
    src/gpu_provider_registry.cpp
)
target_compile_features(keysearcher_gpu_provider_registry PUBLIC cxx_std_17)
target_include_directories(keysearcher_gpu_provider_registry PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(keysearcher_gpu_provider_registry PUBLIC
    keysearcher_gpu_provider_adapter
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(keysearcher_gpu_provider_registry PRIVATE
        src/gpu_provider_registry_linux.cpp
    )
    target_link_libraries(keysearcher_gpu_provider_registry PUBLIC
        keysearcher_gpu_provider_loader
    )
endif()
keysearcher_enable_warnings(keysearcher_gpu_provider_registry)

add_library(keysearcher_gpu_discovery_diagnostic STATIC
    src/gpu_discovery_diagnostic.cpp
)
target_compile_features(keysearcher_gpu_discovery_diagnostic PUBLIC cxx_std_17)
target_include_directories(keysearcher_gpu_discovery_diagnostic PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
keysearcher_enable_warnings(keysearcher_gpu_discovery_diagnostic)
if((WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux") AND
        CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    add_library(keysearcher_cpu_bitslice_avx2 OBJECT
        src/cpu_cmd05_bitslice.cpp
    )
    add_library(keysearcher_cpu_bitslice_sse2 OBJECT
        src/cpu_cmd05_bitslice.cpp
    )
    foreach(bitslice_target IN ITEMS
            keysearcher_cpu_bitslice_avx2
            keysearcher_cpu_bitslice_sse2)
        target_compile_features(${bitslice_target} PRIVATE cxx_std_17)
        target_include_directories(${bitslice_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        keysearcher_enable_warnings(${bitslice_target})
    endforeach()
    target_compile_definitions(keysearcher_cpu_bitslice_avx2 PRIVATE
        KEYSEARCHER_BITSLICE_AVX2=1
    )
    if(MSVC)
        target_compile_options(keysearcher_cpu_bitslice_avx2 PRIVATE /O2 /arch:AVX2)
    else()
        target_compile_options(keysearcher_cpu_bitslice_avx2 PRIVATE -O3 -mavx2)
    endif()
    target_compile_definitions(keysearcher_cpu_bitslice_sse2 PRIVATE
        KEYSEARCHER_BITSLICE_SSE2=1
    )
    if(MSVC)
        target_compile_options(keysearcher_cpu_bitslice_sse2 PRIVATE /O2)
    else()
        target_compile_options(keysearcher_cpu_bitslice_sse2 PRIVATE -O3 -msse2)
    endif()
    target_sources(keysearcher_cpu PRIVATE
        $<TARGET_OBJECTS:keysearcher_cpu_bitslice_avx2>
        $<TARGET_OBJECTS:keysearcher_cpu_bitslice_sse2>
    )
    target_compile_definitions(keysearcher_cpu PRIVATE
        KEYSEARCHER_HAVE_X86_BITSLICE=1
    )
endif()

add_library(keysearcher_reference_shared SHARED
    src/cmd05.cpp
    src/cmd05_c.cpp
    src/nlf.cpp
)
add_library(keysearcher::reference_shared ALIAS keysearcher_reference_shared)
set_target_properties(keysearcher_reference_shared PROPERTIES
    OUTPUT_NAME keysearcher_reference
    # A Windows DLL and a static library both use .lib for their link-time
    # artifact. Keep the DLL's import library distinct so it cannot overwrite
    # the static reference library and silently make the worker depend on the
    # DLL at runtime.
    ARCHIVE_OUTPUT_NAME keysearcher_reference_shared
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

foreach(reference_target IN ITEMS
        keysearcher_reference
        keysearcher_reference_shared)
    target_compile_features(${reference_target} PUBLIC cxx_std_17)
    target_include_directories(${reference_target}
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
endforeach()

if(MSVC)
    target_compile_options(keysearcher_reference PRIVATE /W4)
    target_compile_options(keysearcher_reference_shared PRIVATE /W4)
    target_compile_options(keysearcher_cpu PRIVATE /W4)
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_reference PRIVATE /WX)
        target_compile_options(keysearcher_reference_shared PRIVATE /WX)
        target_compile_options(keysearcher_cpu PRIVATE /WX)
    endif()
else()
    foreach(reference_target IN ITEMS
            keysearcher_reference
            keysearcher_reference_shared)
        target_compile_options(${reference_target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
    endforeach()
    target_compile_options(keysearcher_cpu PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
    )
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_reference PRIVATE -Werror)
        target_compile_options(keysearcher_reference_shared PRIVATE -Werror)
        target_compile_options(keysearcher_cpu PRIVATE -Werror)
    endif()
endif()

if(KEYSEARCHER_BUILD_WORKER)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
            NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND NOT WIN32)
        message(FATAL_ERROR
            "The network worker supports Linux, macOS and Windows only")
    endif()
    if(KEYSEARCHER_BUILD_FPGA AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The FPGA UART backend currently supports Linux only")
    endif()
    find_package(CURL REQUIRED)
    find_package(unofficial-sqlite3 CONFIG QUIET)
    if(TARGET unofficial::sqlite3::sqlite3)
        # The vcpkg config target carries distinct Debug and Release archive
        # paths. CMake's generic FindSQLite3 module can select the Debug archive
        # while generating a multi-configuration MSVC build.
        set(KEYSEARCHER_SQLITE_TARGET unofficial::sqlite3::sqlite3)
    else()
        find_package(SQLite3 REQUIRED)
    endif()
    if(NOT KEYSEARCHER_SQLITE_TARGET AND TARGET SQLite3::SQLite3)
        set(KEYSEARCHER_SQLITE_TARGET SQLite3::SQLite3)
    elseif(NOT KEYSEARCHER_SQLITE_TARGET)
        set(KEYSEARCHER_SQLITE_TARGET SQLite::SQLite3)
    endif()
    if(KEYSEARCHER_STATIC_RUNTIME_DEPS)
        find_package(OpenSSL REQUIRED)
    endif()
    add_library(keysearcher_worker_config STATIC src/executor_config.cpp)
    add_library(keysearcher_executor_failure_policy STATIC
        src/executor_failure_policy.cpp)
    add_library(keysearcher_backend_watchdog STATIC
        src/backend_watchdog.cpp)
    add_library(keysearcher_delayed_progress STATIC
        src/delayed_progress.cpp
        src/operator_log.cpp
    )
    target_compile_features(keysearcher_worker_config PUBLIC cxx_std_17)
    target_compile_features(keysearcher_executor_failure_policy PUBLIC
        cxx_std_17)
    target_compile_features(keysearcher_backend_watchdog PUBLIC cxx_std_17)
    target_compile_features(keysearcher_delayed_progress PUBLIC cxx_std_17)
    target_include_directories(keysearcher_worker_config PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_include_directories(keysearcher_executor_failure_policy PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_include_directories(keysearcher_backend_watchdog PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_include_directories(keysearcher_delayed_progress PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_delayed_progress PUBLIC Threads::Threads)
    target_link_libraries(keysearcher_backend_watchdog PUBLIC
        keysearcher_delayed_progress
        keysearcher_platform
        Threads::Threads
    )
    keysearcher_enable_warnings(keysearcher_worker_config)
    keysearcher_enable_warnings(keysearcher_executor_failure_policy)
    keysearcher_enable_warnings(keysearcher_backend_watchdog)
    keysearcher_enable_warnings(keysearcher_delayed_progress)
    if(WIN32)
        set(KEYSEARCHER_STATE_PLATFORM_SOURCES
            src/node_state_windows.cpp
            src/worker_state_security_windows.cpp
        )
    else()
        set(KEYSEARCHER_STATE_PLATFORM_SOURCES
            src/node_state.cpp
            src/worker_state_security_posix.cpp
        )
    endif()
    add_library(keysearcher_worker_state STATIC
        src/worker_state.cpp
        ${KEYSEARCHER_STATE_PLATFORM_SOURCES}
    )
    add_library(keysearcher_http_retry STATIC src/http_retry.cpp)
    add_library(keysearcher_reconnect_policy STATIC src/reconnect_policy.cpp)
    add_library(keysearcher_http_tls STATIC src/http_tls.cpp)
    add_library(keysearcher_worker_protocol STATIC src/worker_protocol.cpp)
    target_compile_features(keysearcher_http_retry PUBLIC cxx_std_17)
    target_include_directories(keysearcher_http_retry PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_http_retry PUBLIC CURL::libcurl)
    keysearcher_enable_warnings(keysearcher_http_retry)
    target_compile_features(keysearcher_reconnect_policy PUBLIC cxx_std_17)
    target_include_directories(keysearcher_reconnect_policy PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)
    keysearcher_enable_warnings(keysearcher_reconnect_policy)
    target_compile_features(keysearcher_http_tls PUBLIC cxx_std_17)
    target_include_directories(keysearcher_http_tls PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_http_tls PUBLIC CURL::libcurl)
    if(WIN32)
        target_compile_definitions(keysearcher_http_tls PRIVATE
            KEYSEARCHER_REQUIRE_SCHANNEL=1
        )
    endif()
    keysearcher_enable_warnings(keysearcher_http_tls)
    target_compile_features(keysearcher_worker_state PUBLIC cxx_std_17)
    target_include_directories(keysearcher_worker_state PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_worker_state PUBLIC
        keysearcher::reference
        keysearcher_platform
        ${KEYSEARCHER_SQLITE_TARGET}
    )
    keysearcher_enable_warnings(keysearcher_worker_state)
    target_compile_features(keysearcher_worker_protocol PUBLIC cxx_std_17)
    target_include_directories(keysearcher_worker_protocol PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_worker_protocol PUBLIC
        keysearcher::reference
        keysearcher_worker_state
    )
    keysearcher_enable_warnings(keysearcher_worker_protocol)

    add_executable(keysearcher_worker
        src/campaign_runner.cpp
        src/campaign_worker.cpp
        src/field_diagnostic_runner.cpp
        src/gpu_performance_capture.cpp
        src/worker.cpp
        src/worker_cli.cpp
        src/worker_diagnostics.cpp
        src/worker_identity.cpp
        src/worker_http.cpp
    )
    target_compile_features(keysearcher_worker PRIVATE cxx_std_17)
    target_compile_definitions(keysearcher_worker PRIVATE
        KEYSEARCHER_VERSION="${KEYSEARCHER_VERSION}"
        KEYSEARCHER_SOURCE_REVISION="${KEYSEARCHER_SOURCE_REVISION}"
    )
    target_link_libraries(keysearcher_worker PRIVATE
        keysearcher::backend_self_test
        keysearcher_self_test_report
        keysearcher_performance_log
        keysearcher_field_diagnostics
        keysearcher::cpu
        keysearcher_http_retry
        keysearcher_reconnect_policy
        keysearcher_http_tls
        keysearcher_gpu_provider_registry
        keysearcher_gpu_discovery_diagnostic
        keysearcher_delayed_progress
        keysearcher_executor_failure_policy
        keysearcher_backend_watchdog
        keysearcher_worker_config
        keysearcher_worker_protocol
        keysearcher_worker_state
        CURL::libcurl
    )
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_compile_definitions(keysearcher_worker PRIVATE
            KEYSEARCHER_HAVE_DYNAMIC_GPU_PROVIDERS=1
        )
    endif()
    if(KEYSEARCHER_STATIC_RUNTIME_DEPS)
        # The release container supplies static curl and SQLite archives. Curl's
        # imported target does not consistently propagate static TLS libraries
        # across supported CMake versions, so keep that dependency explicit.
        target_link_libraries(keysearcher_worker PRIVATE
            OpenSSL::SSL
            OpenSSL::Crypto
        )
        target_link_options(keysearcher_worker PRIVATE
            -static-libgcc
            -static-libstdc++
        )
    endif()
    if(KEYSEARCHER_BUILD_FPGA)
        add_library(keysearcher_fpga STATIC
            src/fpga_backend.cpp
            src/fpga_protocol.cpp
        )
        target_compile_features(keysearcher_fpga PUBLIC cxx_std_17)
        target_include_directories(keysearcher_fpga
            PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
            PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(keysearcher_fpga PUBLIC
            keysearcher::reference
            keysearcher::cpu
        )
        target_compile_options(keysearcher_fpga PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(keysearcher_fpga PRIVATE -Werror)
        endif()
        target_link_libraries(keysearcher_worker PRIVATE keysearcher_fpga)
        target_compile_definitions(keysearcher_worker PRIVATE
            KEYSEARCHER_HAVE_FPGA_BACKEND=1
        )
    endif()
    if(KEYSEARCHER_BUILD_CUDA)
        target_link_libraries(keysearcher_worker PRIVATE keysearcher_cuda)
        target_compile_definitions(keysearcher_worker PRIVATE
            KEYSEARCHER_HAVE_CUDA_BACKEND=1
        )
    endif()
    if(KEYSEARCHER_BUILD_METAL)
        target_link_libraries(keysearcher_worker PRIVATE keysearcher_metal)
        target_compile_definitions(keysearcher_worker PRIVATE
            KEYSEARCHER_HAVE_METAL_BACKEND=1
        )
    endif()
    keysearcher_enable_warnings(keysearcher_worker)
endif()

if(KEYSEARCHER_BUILD_CUDA)
    add_library(keysearcher_cuda STATIC
        src/cuda/backend_adapter.cpp
        src/cuda/diagnostic_cli.cpp
        src/cuda/engine.cpp
        src/cuda/fibre_core.cu
        src/cuda/nvml_telemetry.cpp
        src/cuda/provider.cpp
        src/cuda/regression.cu
        src/cuda/scalar_core.cu
    )
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_sources(keysearcher_cuda PRIVATE
            src/gpu/linux_hwmon_telemetry.cpp
        )
    endif()
    set_target_properties(keysearcher_cuda PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(keysearcher_cuda PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_include_directories(keysearcher_cuda PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_link_libraries(keysearcher_cuda PUBLIC
        keysearcher::reference
        keysearcher_gpu_core
        keysearcher_gpu_provider_adapter
    )
    target_link_libraries(keysearcher_cuda PRIVATE ${CMAKE_DL_LIBS})
    keysearcher_enable_warnings(keysearcher_cuda)
    if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)61(;|$)")
        # CUDA 12.9 retains Pascal code generation but reports its planned
        # removal as a warning. Pascal is an intentional release target, so do
        # not let that vendor lifecycle warning defeat warnings-as-errors.
        target_compile_options(keysearcher_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
        )
    endif()

    # The diagnostic CLI calls into the engine already compiled for the worker
    # library. This avoids a second, expensive NVCC pass over the same kernels.
    add_executable(keysearcher_cuda_fibre src/cuda/diagnostic_main.cpp)
    target_compile_features(keysearcher_cuda_fibre PRIVATE cxx_std_17)
    target_include_directories(keysearcher_cuda_fibre PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_cuda_fibre PRIVATE keysearcher_cuda)
    keysearcher_enable_warnings(keysearcher_cuda_fibre)
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        foreach(cuda_target IN ITEMS keysearcher_cuda keysearcher_cuda_fibre)
            target_compile_options(${cuda_target} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:--Werror=all-warnings>
            )
        endforeach()
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(keysearcher_gpu_bitslice_tests tests/gpu_bitslice_tests.cpp)
    target_compile_features(keysearcher_gpu_bitslice_tests PRIVATE cxx_std_17)
    target_include_directories(keysearcher_gpu_bitslice_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_gpu_bitslice_tests PRIVATE
        keysearcher_gpu_core
    )
    keysearcher_enable_warnings(keysearcher_gpu_bitslice_tests)
    if(MSVC)
        # Constant truth-table and storage-policy template instantiations
        # intentionally use plain branches because Metal does not support
        # C++17 if-constexpr. MSVC reports those compile-time selections as
        # constant conditionals (C4127) and unreachable branches (C4702).
        target_compile_options(keysearcher_gpu_bitslice_tests PRIVATE
            /wd4127 /wd4702)
    endif()
    add_test(NAME keysearcher_gpu_bitslice COMMAND keysearcher_gpu_bitslice_tests)

    # Execute the ESIMD provider kernel unchanged against host-side SYCL/ESIMD
    # stubs. The provider header uses GCC/Clang always-inline attributes, so
    # this CPU regression test is limited to non-MSVC toolchains.
    if(NOT MSVC)
        add_executable(keysearcher_esimd_kernel_emulation_tests
            tests/esimd_kernel_emulation_tests.cpp)
        target_compile_features(
            keysearcher_esimd_kernel_emulation_tests PRIVATE cxx_std_17)
        target_include_directories(
            keysearcher_esimd_kernel_emulation_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/emulated_sycl
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        # The provider defines GPU unroll pragmas that GCC diagnoses as unknown
        # when compiling the same device header for host execution.
        target_compile_options(keysearcher_esimd_kernel_emulation_tests PRIVATE
            -Wno-unknown-pragmas)
        target_link_libraries(keysearcher_esimd_kernel_emulation_tests PRIVATE
            keysearcher_gpu_core
        )
        keysearcher_enable_warnings(keysearcher_esimd_kernel_emulation_tests)
        add_test(NAME keysearcher_esimd_kernel_emulation
                 COMMAND keysearcher_esimd_kernel_emulation_tests)
    endif()

    add_executable(keysearcher_gpu_fibre_schedule_tests
        tests/gpu_fibre_schedule_tests.cpp
    )
    target_compile_features(keysearcher_gpu_fibre_schedule_tests PRIVATE
        cxx_std_17
    )
    target_include_directories(keysearcher_gpu_fibre_schedule_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_gpu_fibre_schedule_tests PRIVATE
        keysearcher_gpu_core
    )
    keysearcher_enable_warnings(keysearcher_gpu_fibre_schedule_tests)
    add_test(NAME keysearcher_gpu_fibre_schedule
             COMMAND keysearcher_gpu_fibre_schedule_tests)

    add_executable(keysearcher_metal_ternary_tests
        tests/metal_ternary_tests.cpp
    )
    target_compile_features(keysearcher_metal_ternary_tests PRIVATE cxx_std_17)
    target_include_directories(keysearcher_metal_ternary_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    keysearcher_enable_warnings(keysearcher_metal_ternary_tests)
    if(MSVC)
        # The shared Metal/C++ header intentionally uses ordinary branches:
        # Metal does not provide the C++17 if-constexpr construct. On the host,
        # every condition is a template constant and MSVC reports C4127 even
        # though that compile-time selection is the behaviour under test.
        target_compile_options(keysearcher_metal_ternary_tests PRIVATE /wd4127)
    endif()
    add_test(NAME keysearcher_metal_ternary
             COMMAND keysearcher_metal_ternary_tests)

    add_executable(keysearcher_metal_first_round_tests
        tests/metal_first_round_tests.cpp
    )
    target_compile_features(keysearcher_metal_first_round_tests PRIVATE cxx_std_17)
    target_include_directories(keysearcher_metal_first_round_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_metal_first_round_tests PRIVATE
        keysearcher::reference
    )
    keysearcher_enable_warnings(keysearcher_metal_first_round_tests)
    add_test(NAME keysearcher_metal_first_round
             COMMAND keysearcher_metal_first_round_tests)

    add_executable(keysearcher_metal_performance_variants_tests
        tests/metal_performance_variants_tests.cpp
    )
    target_compile_features(keysearcher_metal_performance_variants_tests
        PRIVATE cxx_std_17)
    target_include_directories(keysearcher_metal_performance_variants_tests
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
    keysearcher_enable_warnings(keysearcher_metal_performance_variants_tests)
    add_test(NAME keysearcher_metal_performance_variants
             COMMAND keysearcher_metal_performance_variants_tests)

    if(KEYSEARCHER_BUILD_METAL)
        add_executable(keysearcher_metal_kernel_tests
            tests/metal_kernel_tests.cpp
            tests/gpu_kernel_smoke.cpp
        )
        target_compile_features(keysearcher_metal_kernel_tests PRIVATE cxx_std_17)
        target_include_directories(keysearcher_metal_kernel_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(keysearcher_metal_kernel_tests PRIVATE
            keysearcher_metal
        )
        keysearcher_enable_warnings(keysearcher_metal_kernel_tests)
        add_test(NAME keysearcher_metal_kernel
                 COMMAND keysearcher_metal_kernel_tests)
        set_tests_properties(keysearcher_metal_kernel PROPERTIES
            SKIP_RETURN_CODE 77)
    endif()

    add_executable(keysearcher_reference_tests tests/reference_tests.cpp)
    target_link_libraries(keysearcher_reference_tests PRIVATE
        keysearcher::reference_shared
    )
    add_executable(keysearcher_backend_self_test_tests
        tests/backend_self_test_tests.cpp
    )
    target_link_libraries(keysearcher_backend_self_test_tests PRIVATE
        keysearcher::backend_self_test
    )
    if(MSVC)
        target_compile_options(keysearcher_backend_self_test_tests PRIVATE /W4)
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(keysearcher_backend_self_test_tests PRIVATE /WX)
        endif()
    else()
        target_compile_options(keysearcher_backend_self_test_tests PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(keysearcher_backend_self_test_tests PRIVATE
                -Werror
            )
        endif()
    endif()
    add_executable(keysearcher_self_test_report_tests
        tests/self_test_report_tests.cpp
    )
    target_link_libraries(keysearcher_self_test_report_tests PRIVATE
        keysearcher_self_test_report
    )
    keysearcher_enable_warnings(keysearcher_self_test_report_tests)
    add_executable(keysearcher_performance_log_tests
        tests/performance_log_tests.cpp
    )
    target_link_libraries(keysearcher_performance_log_tests PRIVATE
        keysearcher_performance_log
    )
    keysearcher_enable_warnings(keysearcher_performance_log_tests)
    add_executable(keysearcher_field_diagnostics_tests
        tests/field_diagnostics_tests.cpp
    )
    target_link_libraries(keysearcher_field_diagnostics_tests PRIVATE
        keysearcher_field_diagnostics
    )
    keysearcher_enable_warnings(keysearcher_field_diagnostics_tests)
    add_executable(keysearcher_gpu_provider_abi_tests
        tests/gpu_provider_abi_tests.cpp
    )
    target_compile_features(keysearcher_gpu_provider_abi_tests PRIVATE cxx_std_17)
    target_include_directories(keysearcher_gpu_provider_abi_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_gpu_provider_abi_tests PRIVATE
        keysearcher_gpu_provider_adapter
    )
    if(TARGET keysearcher_gpu_provider_loader)
        add_library(keysearcher_mock_gpu_runtime SHARED
            tests/mock_gpu_runtime.cpp
        )
        set_target_properties(keysearcher_mock_gpu_runtime PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mock-runtime"
            OUTPUT_NAME keysearcher_mock_gpu_runtime
        )
        add_library(keysearcher_mock_dynamic_gpu_provider SHARED
            tests/mock_dynamic_gpu_provider.cpp
        )
        set_target_properties(keysearcher_mock_dynamic_gpu_provider PROPERTIES
            BUILD_RPATH "$ORIGIN/mock-runtime"
            BUILD_WITH_INSTALL_RPATH ON
            INSTALL_RPATH "$ORIGIN/mock-runtime"
        )
        target_link_libraries(keysearcher_mock_dynamic_gpu_provider PRIVATE
            keysearcher_mock_gpu_runtime
        )
        add_library(keysearcher_not_gpu_provider SHARED
            tests/not_gpu_provider.cpp
        )
        foreach(registry_provider IN ITEMS cuda hip sycl)
            set(registry_target
                keysearcher_mock_registry_${registry_provider}_provider)
            add_library(${registry_target} SHARED
                tests/mock_registry_gpu_provider.cpp
            )
            target_compile_features(${registry_target} PRIVATE cxx_std_17)
            target_include_directories(${registry_target} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
            )
            target_compile_definitions(${registry_target} PRIVATE
                KEYSEARCHER_TEST_PROVIDER_NAME="${registry_provider}"
            )
            if(registry_provider STREQUAL "cuda")
                target_compile_definitions(${registry_target} PRIVATE
                    KEYSEARCHER_TEST_PROVIDER_STABLE_ID="cuda-aaaa"
                )
            elseif(registry_provider STREQUAL "hip")
                target_compile_definitions(${registry_target} PRIVATE
                    KEYSEARCHER_TEST_PROVIDER_STABLE_ID="hip-bbbb"
                )
            else()
                target_compile_definitions(${registry_target} PRIVATE
                    KEYSEARCHER_TEST_PROVIDER_STABLE_ID="sycl-cccc"
                )
            endif()
            keysearcher_enable_warnings(${registry_target})
        endforeach()
        foreach(provider_test_library IN ITEMS
                keysearcher_mock_gpu_runtime
                keysearcher_mock_dynamic_gpu_provider
                keysearcher_not_gpu_provider)
            target_compile_features(${provider_test_library} PRIVATE cxx_std_17)
            target_include_directories(${provider_test_library} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/include
            )
            target_compile_options(${provider_test_library} PRIVATE
                -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
            )
            if(KEYSEARCHER_WARNINGS_AS_ERRORS)
                target_compile_options(${provider_test_library} PRIVATE -Werror)
            endif()
        endforeach()

        add_executable(keysearcher_gpu_provider_loader_tests
            tests/gpu_provider_loader_tests.cpp
        )
        add_executable(keysearcher_gpu_provider_registry_tests
            tests/gpu_provider_registry_tests.cpp
        )
        target_compile_features(keysearcher_gpu_provider_loader_tests PRIVATE
            cxx_std_17
        )
        target_include_directories(keysearcher_gpu_provider_loader_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(keysearcher_gpu_provider_loader_tests PRIVATE
            keysearcher_gpu_provider_loader
        )
        target_compile_features(keysearcher_gpu_provider_registry_tests PRIVATE
            cxx_std_17
        )
        target_include_directories(keysearcher_gpu_provider_registry_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(keysearcher_gpu_provider_registry_tests PRIVATE
            keysearcher_gpu_provider_registry
            keysearcher::backend_self_test
        )
        target_compile_options(keysearcher_gpu_provider_loader_tests PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(keysearcher_gpu_provider_loader_tests PRIVATE
                -Werror
            )
        endif()
        keysearcher_enable_warnings(keysearcher_gpu_provider_registry_tests)
    endif()
    if(MSVC)
        target_compile_options(keysearcher_gpu_provider_abi_tests PRIVATE /W4)
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(keysearcher_gpu_provider_abi_tests PRIVATE /WX)
        endif()
    else()
        target_compile_options(keysearcher_gpu_provider_abi_tests PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(keysearcher_gpu_provider_abi_tests PRIVATE -Werror)
        endif()
    endif()
    add_test(NAME keysearcher_reference COMMAND keysearcher_reference_tests)
    add_test(NAME keysearcher_backend_self_test
        COMMAND keysearcher_backend_self_test_tests)
    add_test(NAME keysearcher_self_test_report
        COMMAND keysearcher_self_test_report_tests)
    add_test(NAME keysearcher_performance_log
        COMMAND keysearcher_performance_log_tests)
    add_test(NAME keysearcher_field_diagnostics
        COMMAND keysearcher_field_diagnostics_tests)
    add_test(NAME keysearcher_build_identity
        COMMAND ${CMAKE_COMMAND}
            -DKEYSEARCHER_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DKEYSEARCHER_TEST_TEMP_DIR=${CMAKE_CURRENT_BINARY_DIR}/build-identity-test
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/build_identity_tests.cmake)
    if(UNIX)
        add_test(NAME keysearcher_build_identity_shell
            COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/build_identity_tests.sh
                ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # This runner qualifies the Linux release archive. Its subprocess
        # fixtures are therefore executable POSIX files, not Windows binaries.
        add_test(NAME keysearcher_release_qualification
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/qualification_runner_tests.py)
        add_test(NAME keysearcher_release_promotion
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/release_promotion_tests.py)
        add_test(NAME keysearcher_gpu_build_cache_boundary
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/build_cache_boundary_tests.py)
        add_test(NAME keysearcher_multigpu_runtime_policy
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_policy_tests.py)
        add_test(NAME keysearcher_xilinx_programmer
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/program_xilinx_fpga_tests.py)
    endif()
    add_test(NAME keysearcher_gpu_provider_abi
        COMMAND keysearcher_gpu_provider_abi_tests)
    add_executable(keysearcher_gpu_discovery_diagnostic_tests
        tests/gpu_discovery_diagnostic_tests.cpp)
    target_link_libraries(keysearcher_gpu_discovery_diagnostic_tests PRIVATE
        keysearcher_gpu_discovery_diagnostic)
    keysearcher_enable_warnings(keysearcher_gpu_discovery_diagnostic_tests)
    add_test(NAME keysearcher_gpu_discovery_diagnostic
        COMMAND keysearcher_gpu_discovery_diagnostic_tests)
    if(TARGET keysearcher_gpu_provider_loader_tests)
        add_test(NAME keysearcher_gpu_provider_loader
            COMMAND keysearcher_gpu_provider_loader_tests
                $<TARGET_FILE:keysearcher_mock_dynamic_gpu_provider>
                $<TARGET_FILE:keysearcher_not_gpu_provider>
                $<TARGET_FILE:keysearcher_mock_gpu_runtime>
        )
        add_test(NAME keysearcher_gpu_provider_registry
            COMMAND keysearcher_gpu_provider_registry_tests
                $<TARGET_FILE:keysearcher_mock_registry_cuda_provider>
                $<TARGET_FILE:keysearcher_mock_registry_hip_provider>
                $<TARGET_FILE:keysearcher_mock_registry_sycl_provider>
                $<TARGET_FILE:keysearcher_not_gpu_provider>
        )
    endif()

    if(TARGET keysearcher_platform)
        add_executable(keysearcher_cpu_tests tests/cpu_search_tests.cpp)
        target_link_libraries(keysearcher_cpu_tests PRIVATE
            keysearcher::cpu
            keysearcher::backend_self_test
        )
        target_include_directories(keysearcher_cpu_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        if(TARGET keysearcher_cpu_bitslice_sse2)
            target_compile_definitions(keysearcher_cpu_tests PRIVATE
                KEYSEARCHER_TEST_X86_BITSLICE=1)
        endif()
        keysearcher_enable_warnings(keysearcher_cpu_tests)
        add_test(NAME keysearcher_cpu COMMAND keysearcher_cpu_tests)
    endif()

    if(TARGET keysearcher_worker_state)
        add_executable(keysearcher_gpu_policy_tests
            tests/gpu_policy_tests.cpp
            src/gpu/linux_hwmon_telemetry.cpp
        )
        target_include_directories(keysearcher_gpu_policy_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(keysearcher_gpu_policy_tests PRIVATE
            keysearcher_gpu_provider_adapter)
        keysearcher_enable_warnings(keysearcher_gpu_policy_tests)
        add_test(NAME keysearcher_gpu_policy
            COMMAND keysearcher_gpu_policy_tests)
        add_executable(keysearcher_worker_protocol_tests
            tests/worker_protocol_tests.cpp)
        target_link_libraries(keysearcher_worker_protocol_tests PRIVATE
            keysearcher_worker_protocol)
        keysearcher_enable_warnings(keysearcher_worker_protocol_tests)
        add_test(NAME keysearcher_worker_protocol
            COMMAND keysearcher_worker_protocol_tests
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/worker-v1-assignment.json
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/worker-v1-diagnostic.json
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/worker-v1-assignment-state.json
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures)
        add_executable(keysearcher_executor_config_tests
            tests/executor_config_tests.cpp
        )
        add_executable(keysearcher_executor_failure_policy_tests
            tests/executor_failure_policy_tests.cpp
        )
        add_executable(keysearcher_backend_watchdog_tests
            tests/backend_watchdog_tests.cpp
        )
        add_executable(keysearcher_delayed_progress_tests
            tests/delayed_progress_tests.cpp
        )
        target_link_libraries(keysearcher_executor_config_tests PRIVATE
            keysearcher_worker_config
        )
        target_link_libraries(keysearcher_executor_failure_policy_tests PRIVATE
            keysearcher_executor_failure_policy
        )
        target_link_libraries(keysearcher_backend_watchdog_tests PRIVATE
            keysearcher_backend_watchdog
        )
        target_link_libraries(keysearcher_delayed_progress_tests PRIVATE
            keysearcher_delayed_progress
        )
        keysearcher_enable_warnings(keysearcher_executor_config_tests)
        keysearcher_enable_warnings(keysearcher_executor_failure_policy_tests)
        keysearcher_enable_warnings(keysearcher_backend_watchdog_tests)
        keysearcher_enable_warnings(keysearcher_delayed_progress_tests)
        if(WIN32)
            add_executable(keysearcher_worker_state_tests
                tests/windows_worker_state_tests.cpp)
        else()
            add_executable(keysearcher_worker_state_tests
                tests/worker_state_tests.cpp)
        endif()
        add_executable(keysearcher_http_retry_tests tests/http_retry_tests.cpp)
        add_executable(keysearcher_reconnect_policy_tests
            tests/reconnect_policy_tests.cpp)
        add_executable(keysearcher_http_tls_tests tests/http_tls_tests.cpp)
        target_link_libraries(keysearcher_http_retry_tests PRIVATE
            keysearcher_http_retry
        )
        keysearcher_enable_warnings(keysearcher_http_retry_tests)
        target_link_libraries(keysearcher_reconnect_policy_tests PRIVATE
            keysearcher_reconnect_policy)
        keysearcher_enable_warnings(keysearcher_reconnect_policy_tests)
        target_link_libraries(keysearcher_http_tls_tests PRIVATE
            keysearcher_http_tls
        )
        keysearcher_enable_warnings(keysearcher_http_tls_tests)
        target_link_libraries(keysearcher_worker_state_tests PRIVATE
            keysearcher_worker_state
        )
        keysearcher_enable_warnings(keysearcher_worker_state_tests)
        add_test(NAME keysearcher_executor_config
            COMMAND keysearcher_executor_config_tests)
        add_test(NAME keysearcher_executor_failure_policy
            COMMAND keysearcher_executor_failure_policy_tests)
        add_test(NAME keysearcher_backend_watchdog
            COMMAND keysearcher_backend_watchdog_tests)
        add_test(NAME keysearcher_delayed_progress
            COMMAND keysearcher_delayed_progress_tests)
        add_test(NAME keysearcher_worker_state COMMAND keysearcher_worker_state_tests)
        add_test(NAME keysearcher_http_retry COMMAND keysearcher_http_retry_tests)
        add_test(NAME keysearcher_reconnect_policy
            COMMAND keysearcher_reconnect_policy_tests)
        add_test(NAME keysearcher_http_tls COMMAND keysearcher_http_tls_tests)
        add_test(NAME keysearcher_worker_cpu_no_gpus_cli
            COMMAND keysearcher_worker
                --server https://keysearcher.philpem.me.uk
                --backend cpu
                --cpu-threads 12
                --cpu-priority idle
                --no-gpus
                --list-devices)
        add_test(NAME keysearcher_worker_cli_errors
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_cli_tests.py
                $<TARGET_FILE:keysearcher_worker>
                ${KEYSEARCHER_VERSION}
        )
    endif()

    # This integration distinguishes immediate admission shutdown from the
    # FPGA executor's own ten-second escalation. Full CPU instrumentation can
    # spend longer than that in startup, while the underlying policies and
    # platform shutdown mechanism remain covered by sanitizer unit tests.
    if(TARGET keysearcher_fpga AND NOT KEYSEARCHER_ENABLE_SANITIZERS)
        add_executable(keysearcher_fpga_protocol_tests
            tests/fpga_protocol_tests.cpp
        )
        add_executable(keysearcher_fpga_backend_tests
            tests/fpga_backend_tests.cpp
        )
        target_compile_features(keysearcher_fpga_protocol_tests PRIVATE cxx_std_17)
        target_compile_features(keysearcher_fpga_backend_tests PRIVATE cxx_std_17)
        target_include_directories(keysearcher_fpga_protocol_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_include_directories(keysearcher_fpga_backend_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(keysearcher_fpga_protocol_tests PRIVATE
            keysearcher_fpga
        )
        target_link_libraries(keysearcher_fpga_backend_tests PRIVATE
            keysearcher_fpga
            Threads::Threads
        )
        target_compile_options(keysearcher_fpga_protocol_tests PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
        target_compile_options(keysearcher_fpga_backend_tests PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(keysearcher_fpga_protocol_tests PRIVATE -Werror)
            target_compile_options(keysearcher_fpga_backend_tests PRIVATE -Werror)
        endif()
        add_test(NAME keysearcher_fpga_protocol
            COMMAND keysearcher_fpga_protocol_tests)
        add_test(NAME keysearcher_fpga_backend
            COMMAND keysearcher_fpga_backend_tests)
    endif()

    if(TARGET keysearcher_cuda)
        add_executable(keysearcher_nvml_telemetry_tests
            tests/nvml_telemetry_tests.cpp)
        target_include_directories(keysearcher_nvml_telemetry_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(keysearcher_nvml_telemetry_tests PRIVATE
            keysearcher_cuda)
        keysearcher_enable_warnings(keysearcher_nvml_telemetry_tests)
        add_test(NAME keysearcher_nvml_telemetry
            COMMAND keysearcher_nvml_telemetry_tests)
        add_executable(keysearcher_cuda_tests
            tests/cuda_search_tests.cpp
            tests/gpu_kernel_smoke.cpp
        )
        target_compile_features(keysearcher_cuda_tests PRIVATE cxx_std_17)
        target_link_libraries(keysearcher_cuda_tests PRIVATE
            keysearcher_cuda
            CUDA::cudart
        )
        add_test(NAME keysearcher_cuda COMMAND keysearcher_cuda_tests)
        set_tests_properties(keysearcher_cuda PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

if(BUILD_TESTING AND (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
   CMAKE_SYSTEM_NAME STREQUAL "Darwin") AND
   TARGET keysearcher_worker_state)
    add_executable(keysearcher_platform_shutdown_tests
        tests/platform_shutdown_tests.cpp
    )
    target_include_directories(keysearcher_platform_shutdown_tests PRIVATE src)
    target_link_libraries(keysearcher_platform_shutdown_tests PRIVATE
        keysearcher_platform
    )
    keysearcher_enable_warnings(keysearcher_platform_shutdown_tests)
    add_test(NAME platform_shutdown COMMAND keysearcher_platform_shutdown_tests)
    add_test(NAME platform_internal_shutdown
        COMMAND keysearcher_platform_shutdown_tests --internal)
    add_test(NAME worker_shutdown_integration
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_shutdown_integration.py
                $<TARGET_FILE:keysearcher_worker>
    )
    set_tests_properties(worker_shutdown_integration PROPERTIES TIMEOUT 60)
    add_test(NAME worker_runtime_integration
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_runtime_integration.py
                $<TARGET_FILE:keysearcher_worker>
    )
    set_tests_properties(worker_runtime_integration PROPERTIES TIMEOUT 45)
    add_test(NAME worker_reconnect_integration
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_reconnect_integration.py
            $<TARGET_FILE:keysearcher_worker>)
    # This fixture covers three independently bounded process-lifecycle
    # scenarios. AddressSanitizer makes their real CPU searches substantially
    # slower, so the CTest envelope must cover the complete fixture rather than
    # expiring during a healthy instrumented search.
    set_tests_properties(worker_reconnect_integration PROPERTIES TIMEOUT 240)
    # This integration distinguishes immediate CPU-admission shutdown from the
    # FPGA reconstruction policy's own ten-second escalation. Instrumented CPU
    # startup exceeds that window, while the underlying policies and shutdown
    # machinery are covered by sanitizer-enabled unit tests.
    if(TARGET keysearcher_fpga AND NOT KEYSEARCHER_ENABLE_SANITIZERS)
        add_test(NAME worker_admission_integration
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_admission_integration.py
                $<TARGET_FILE:keysearcher_worker>)
        set_tests_properties(worker_admission_integration PROPERTIES TIMEOUT 15)
    endif()
endif()
