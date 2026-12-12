cmake_minimum_required(VERSION 3.20)

project(keysearcher VERSION 0.1.0 LANGUAGES CXX)

option(KEYSEARCHER_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(KEYSEARCHER_ENABLE_SANITIZERS "Enable address and undefined behavior checks" OFF)

add_library(keysearcher_reference STATIC
    src/cmd05.cpp
    src/nlf.cpp
)
add_library(keysearcher::reference ALIAS keysearcher_reference)

add_library(keysearcher_reference_shared SHARED
    src/cmd05.cpp
    src/cmd05_c.cpp
    src/nlf.cpp
)
add_library(keysearcher::reference_shared ALIAS keysearcher_reference_shared)
set_target_properties(keysearcher_reference_shared PROPERTIES
    OUTPUT_NAME keysearcher_reference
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
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_reference PRIVATE /WX)
        target_compile_options(keysearcher_reference_shared PRIVATE /WX)
    endif()
else()
    foreach(reference_target IN ITEMS
            keysearcher_reference
            keysearcher_reference_shared)
        target_compile_options(${reference_target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion
        )
    endforeach()
    if(KEYSEARCHER_WARNINGS_AS_ERRORS)
        target_compile_options(keysearcher_reference PRIVATE -Werror)
        target_compile_options(keysearcher_reference_shared PRIVATE -Werror)
    endif()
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
        target_link_options(keysearcher_reference_shared PRIVATE
            -fsanitize=address,undefined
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
