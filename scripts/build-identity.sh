#!/usr/bin/env bash
# Resolve the source and worker identities used by Docker packaging entry
# points. Host CMake is deliberately not required by those entry points, so
# this shell boundary mirrors the top-level CMake policy for checkout and Git
# archive builds while preserving explicit release-workflow overrides.

keysearcher_resolve_source_revision() {
    local revision=${KEYSEARCHER_SOURCE_REVISION:-}
    if [[ -z "$revision" ]]; then
        local repository_root=
        repository_root=$(git rev-parse --show-toplevel 2>/dev/null || true)
        if [[ "$repository_root" == "$(pwd -P)" ]]; then
            revision=$(git rev-parse HEAD)
        elif [[ -f .git_archival.txt ]]; then
            revision=$(sed -nE \
                's/^node: ([0-9a-f]{40}|[0-9a-f]{64})$/\1/p' \
                .git_archival.txt)
        fi
    fi
    if [[ ! "$revision" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]]; then
        echo "invalid source revision: $revision" >&2
        return 2
    fi
    printf '%s\n' "$revision"
}

keysearcher_resolve_worker_version() {
    local source_revision=$1
    local version=${KEYSEARCHER_VERSION:-}
    if [[ -z "$version" ]]; then
        version=$(sed -nE \
            's/^project\(keysearcher VERSION ([0-9]+\.[0-9]+\.[0-9]+).*$/\1/p' \
            CMakeLists.txt)
        version="${version}+g${source_revision:0:7}"
    fi
    local version_pattern=
    version_pattern='^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z][0-9A-Za-z.-]*)?(\+[0-9A-Za-z][0-9A-Za-z.-]*)?$'
    if [[ ! "$version" =~ $version_pattern ]]; then
        echo "invalid worker version: $version" >&2
        return 2
    fi
    printf '%s\n' "$version"
}
