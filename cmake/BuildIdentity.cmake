# SPDX-License-Identifier: GPL-3.0-or-later
#
# Resolve source and worker identities for ordinary builds and release builds.
# Explicit CMake overrides remain authoritative. Otherwise a Git checkout uses
# its current commit, while a Git archive uses the commit substituted into
# .git_archival.txt. This keeps archive builds identifiable without requiring
# a .git directory.

include_guard(GLOBAL)

# Set result to true only for a full SHA-1 or SHA-256 Git object ID.
function(keysearcher_is_object_id candidate result)
    string(LENGTH "${candidate}" candidate_length)
    if(candidate MATCHES "^[0-9a-f]+$" AND
            (candidate_length EQUAL 40 OR candidate_length EQUAL 64))
        set("${result}" TRUE PARENT_SCOPE)
    else()
        set("${result}" FALSE PARENT_SCOPE)
    endif()
endfunction()

# Return the checkout or exported-archive revision, or "unknown" when neither
# identity source is available. The caller remains responsible for validating
# an explicit override because this function handles automatic discovery only.
function(keysearcher_resolve_source_revision result source_directory)
    set(resolved_revision "unknown")

    # Do not inherit a containing repository when configuring an extracted
    # source archive from a directory beneath some unrelated checkout.
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" rev-parse --show-toplevel
            WORKING_DIRECTORY "${source_directory}"
            RESULT_VARIABLE root_status
            OUTPUT_VARIABLE repository_root
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(root_status EQUAL 0)
            file(REAL_PATH "${source_directory}" source_directory_real)
            file(REAL_PATH "${repository_root}" repository_root_real)
            if(source_directory_real STREQUAL repository_root_real)
                execute_process(
                    COMMAND "${GIT_EXECUTABLE}" rev-parse --verify HEAD
                    WORKING_DIRECTORY "${source_directory}"
                    RESULT_VARIABLE revision_status
                    OUTPUT_VARIABLE git_revision
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET
                )
                keysearcher_is_object_id("${git_revision}" valid_revision)
                if(revision_status EQUAL 0 AND valid_revision)
                    set(resolved_revision "${git_revision}")
                endif()
            endif()
        endif()
    endif()

    if(resolved_revision STREQUAL "unknown" AND
            EXISTS "${source_directory}/.git_archival.txt")
        file(STRINGS "${source_directory}/.git_archival.txt" archival_lines)
        foreach(line IN LISTS archival_lines)
            if(line MATCHES "^node: ([0-9a-f]+)$")
                set(archive_revision "${CMAKE_MATCH_1}")
                keysearcher_is_object_id(
                    "${archive_revision}" valid_archive_revision)
                if(valid_archive_revision)
                    set(resolved_revision "${archive_revision}")
                    break()
                endif()
            endif()
        endforeach()
    endif()

    set("${result}" "${resolved_revision}" PARENT_SCOPE)
endfunction()

# Preserve a non-empty release override. Ordinary source builds qualify the
# human-facing worker version with a seven-character revision. The separate
# source revision remains the complete object ID for provenance and release
# qualification.
function(keysearcher_resolve_worker_version
        result base_version version_override source_revision)
    if(NOT version_override STREQUAL "")
        set(resolved_version "${version_override}")
    elseif(source_revision STREQUAL "unknown")
        set(resolved_version "${base_version}")
    else()
        string(SUBSTRING "${source_revision}" 0 7 short_revision)
        set(resolved_version "${base_version}+g${short_revision}")
    endif()
    set("${result}" "${resolved_version}" PARENT_SCOPE)
endfunction()
