cmake_minimum_required(VERSION 3.20)

project(keysearcher VERSION 0.1.0 LANGUAGES CXX)

option(KEYSEARCHER_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(KEYSEARCHER_ENABLE_SANITIZERS "Enable address and undefined behavior checks" OFF)

add_library(keysearcher_reference STATIC
    src/cmd05.cpp
    src/nlf.cpp
)
add_library(keysearcher::reference ALIAS keysearcher_reference)

target_compile_features(keysearcher_reference PUBLIC cxx_std_17)
target_include_directories(keysearcher_reference
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(keysearcher_reference PRIVATE /W4)
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_reference PRIVATE /WX)
    endif()
else()
    target_compile_options(keysearcher_reference PRIVATE
        -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
    )
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_reference PRIVATE -Werror)
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(keysearcher_reference_tests tests/reference_tests.cpp)
    target_link_libraries(keysearcher_reference_tests PRIVATE keysearcher::reference)
    if(KEYSEARCHER_ENABLE_SANITIZERS AND NOT MSVC)
        target_compile_options(keysearcher_reference PRIVATE
            -fsanitize=address,undefined -fno-omit-frame-pointer
        )
        target_compile_options(keysearcher_reference_tests PRIVATE
            -fsanitize=address,undefined -fno-omit-frame-pointer
        )
        target_link_options(keysearcher_reference_tests PRIVATE
            -fsanitize=address,undefined
        )
    endif()
    add_test(NAME keysearcher_reference COMMAND keysearcher_reference_tests)
endif()
