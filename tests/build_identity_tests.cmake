# SPDX-License-Identifier: GPL-3.0-or-later
#
# Exercise build identity resolution independently of a worker build. The
# archive cases use directories below the checkout deliberately: resolution
# must not mistake the containing Keysearcher repository for archive identity.

if(NOT DEFINED KEYSEARCHER_SOURCE_DIR OR
        NOT DEFINED KEYSEARCHER_TEST_TEMP_DIR)
    message(FATAL_ERROR "build identity test paths were not provided")
endif()

include("${KEYSEARCHER_SOURCE_DIR}/cmake/BuildIdentity.cmake")

find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --verify HEAD
        WORKING_DIRECTORY "${KEYSEARCHER_SOURCE_DIR}"
        RESULT_VARIABLE git_status
        OUTPUT_VARIABLE expected_checkout_revision
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT git_status EQUAL 0)
        message(FATAL_ERROR
            "cannot read checkout revision for build identity test")
    endif()

    keysearcher_resolve_source_revision(
        checkout_revision "${KEYSEARCHER_SOURCE_DIR}")
    if(NOT checkout_revision STREQUAL expected_checkout_revision)
        message(FATAL_ERROR
            "checkout revision mismatch: expected ${expected_checkout_revision}, "
            "got ${checkout_revision}")
    endif()
else()
    message(STATUS
        "Git is unavailable; skipping checkout build identity test case")
endif()

set(archive_directory "${KEYSEARCHER_TEST_TEMP_DIR}/archive")
file(REMOVE_RECURSE "${archive_directory}")
file(MAKE_DIRECTORY "${archive_directory}")
set(archive_revision "1111111111111111111111111111111111111111")
file(WRITE "${archive_directory}/.git_archival.txt"
    "node: ${archive_revision}\n")
keysearcher_resolve_source_revision(
    detected_archive_revision "${archive_directory}")
if(NOT detected_archive_revision STREQUAL archive_revision)
    message(FATAL_ERROR
        "archive revision mismatch: expected ${archive_revision}, got ${detected_archive_revision}")
endif()

file(WRITE "${archive_directory}/.git_archival.txt"
    "node: $Format:%H$\n")
keysearcher_resolve_source_revision(
    unexpanded_archive_revision "${archive_directory}")
if(NOT unexpanded_archive_revision STREQUAL "unknown")
    message(FATAL_ERROR
        "unexpanded archive revision was accepted: ${unexpanded_archive_revision}")
endif()

keysearcher_resolve_worker_version(
    checkout_version "0.8.3" "" "${archive_revision}")
if(NOT checkout_version STREQUAL "0.8.3+g1111111")
    message(FATAL_ERROR "checkout worker version was not revision-qualified")
endif()

set(sha256_revision
    "2222222222222222222222222222222222222222222222222222222222222222")
keysearcher_resolve_worker_version(
    sha256_version "0.8.3" "" "${sha256_revision}")
if(NOT sha256_version STREQUAL "0.8.3+g2222222")
    message(FATAL_ERROR "SHA-256 worker version was not abbreviated")
endif()

keysearcher_resolve_worker_version(
    unknown_version "0.8.3" "" "unknown")
if(NOT unknown_version STREQUAL "0.8.3")
    message(FATAL_ERROR "unknown revision changed the worker version")
endif()

keysearcher_resolve_worker_version(
    release_version "0.8.3" "0.8.3" "${archive_revision}")
if(NOT release_version STREQUAL "0.8.3")
    message(FATAL_ERROR "explicit release version was not preserved")
endif()
