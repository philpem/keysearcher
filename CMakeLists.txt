cmake_minimum_required(VERSION 3.20)

project(keysearcher VERSION 0.1.0 LANGUAGES CXX)

option(KEYSEARCHER_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(KEYSEARCHER_ENABLE_SANITIZERS "Enable address and undefined behavior checks" OFF)
option(KEYSEARCHER_BUILD_WORKER "Build the Linux HTTP worker executable" ON)
option(KEYSEARCHER_BUILD_CUDA "Build the standalone CUDA fibre engine" OFF)

if(KEYSEARCHER_BUILD_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "KEYSEARCHER_BUILD_CUDA requires the CUDA toolkit")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
    enable_language(CUDA)
endif()

add_library(keysearcher_reference STATIC
    src/cmd05.cpp
    src/nlf.cpp
)
add_library(keysearcher::reference ALIAS keysearcher_reference)

add_library(keysearcher_cpu STATIC src/cpu_search.cpp)
add_library(keysearcher::cpu ALIAS keysearcher_cpu)
target_compile_features(keysearcher_cpu PUBLIC cxx_std_17)
target_include_directories(keysearcher_cpu PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(keysearcher_cpu PUBLIC keysearcher::reference)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
        CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    target_sources(keysearcher_cpu PRIVATE src/cpu_cmd05_bitslice.cpp)
    target_compile_definitions(keysearcher_cpu PRIVATE
        KEYSEARCHER_HAVE_AVX2_BITSLICE=1
    )
    set_source_files_properties(src/cpu_cmd05_bitslice.cpp PROPERTIES
        COMPILE_OPTIONS "-mavx2;-O3"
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
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The network worker currently supports Linux only")
    endif()
    find_package(CURL REQUIRED)
    find_package(SQLite3 REQUIRED)
    add_library(keysearcher_worker_state STATIC src/worker_state.cpp)
    target_compile_features(keysearcher_worker_state PUBLIC cxx_std_17)
    target_include_directories(keysearcher_worker_state PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(keysearcher_worker_state PUBLIC
        keysearcher::reference
        SQLite::SQLite3
    )
    target_compile_options(keysearcher_worker_state PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
    )

    add_executable(keysearcher_worker src/worker.cpp)
    target_compile_features(keysearcher_worker PRIVATE cxx_std_17)
    target_link_libraries(keysearcher_worker PRIVATE
        keysearcher::cpu
        keysearcher_worker_state
        CURL::libcurl
    )
    target_compile_options(keysearcher_worker PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
    )
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_worker_state PRIVATE -Werror)
        target_compile_options(keysearcher_worker PRIVATE -Werror)
    endif()
endif()

if(KEYSEARCHER_BUILD_CUDA)
    add_executable(keysearcher_cuda_fibre src/cuda_fibre_engine.cu)
    set_target_properties(keysearcher_cuda_fibre PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_include_directories(keysearcher_cuda_fibre PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(keysearcher_reference_tests tests/reference_tests.cpp)
    target_link_libraries(keysearcher_reference_tests PRIVATE
        keysearcher::reference_shared
    )
    if(KEYSEARCHER_ENABLE_SANITIZERS AND NOT MSVC)
        target_compile_options(keysearcher_reference PRIVATE
            -fsanitize=address,undefined -fno-omit-frame-pointer
        )
        target_compile_options(keysearcher_reference_shared PRIVATE
            -fsanitize=address,undefined -fno-omit-frame-pointer
        )
        target_compile_options(keysearcher_cpu PRIVATE
            -fsanitize=address,undefined -fno-omit-frame-pointer
        )
        target_link_options(keysearcher_reference_shared PRIVATE
            -fsanitize=address,undefined
        )
        target_link_options(keysearcher_cpu PRIVATE
            -fsanitize=address,undefined
        )
        target_compile_options(keysearcher_reference_tests PRIVATE
            -fsanitize=address,undefined -fno-omit-frame-pointer
        )
        target_link_options(keysearcher_reference_tests PRIVATE
            -fsanitize=address,undefined
        )
        if(TARGET keysearcher_worker)
            target_compile_options(keysearcher_worker_state PRIVATE
                -fsanitize=address,undefined -fno-omit-frame-pointer
            )
            target_link_options(keysearcher_worker_state PRIVATE
                -fsanitize=address,undefined
            )
            target_compile_options(keysearcher_worker PRIVATE
                -fsanitize=address,undefined -fno-omit-frame-pointer
            )
            target_link_options(keysearcher_worker PRIVATE
                -fsanitize=address,undefined
            )
        endif()
    endif()
    add_test(NAME keysearcher_reference COMMAND keysearcher_reference_tests)

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND
            CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
        add_executable(keysearcher_cpu_tests tests/cpu_search_tests.cpp)
        target_link_libraries(keysearcher_cpu_tests PRIVATE keysearcher::cpu)
        target_include_directories(keysearcher_cpu_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        if(KEYSEARCHER_ENABLE_SANITIZERS AND NOT MSVC)
            target_compile_options(keysearcher_cpu_tests PRIVATE
                -fsanitize=address,undefined -fno-omit-frame-pointer
            )
            target_link_options(keysearcher_cpu_tests PRIVATE
                -fsanitize=address,undefined
            )
        endif()
        add_test(NAME keysearcher_cpu COMMAND keysearcher_cpu_tests)
    endif()

    if(TARGET keysearcher_worker_state)
        add_executable(keysearcher_worker_state_tests tests/worker_state_tests.cpp)
        target_link_libraries(keysearcher_worker_state_tests PRIVATE
            keysearcher_worker_state
        )
        target_compile_options(keysearcher_worker_state_tests PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
        if(KEYSEARCHER_WARNINGS_AS_ERRORS)
            target_compile_options(keysearcher_worker_state_tests PRIVATE -Werror)
        endif()
        if(KEYSEARCHER_ENABLE_SANITIZERS AND NOT MSVC)
            target_compile_options(keysearcher_worker_state_tests PRIVATE
                -fsanitize=address,undefined -fno-omit-frame-pointer
            )
            target_link_options(keysearcher_worker_state_tests PRIVATE
                -fsanitize=address,undefined
            )
        endif()
        add_test(NAME keysearcher_worker_state COMMAND keysearcher_worker_state_tests)
    endif()
endif()
