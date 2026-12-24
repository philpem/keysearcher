#!/usr/bin/env bash
# Verify the shell identity boundary used by Docker packaging without invoking
# Docker. Checkout, archive and explicit release identities must match the
# top-level CMake policy.
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $0 SOURCE-DIRECTORY" >&2
    exit 2
fi

source_directory=$1
source "$source_directory/scripts/build-identity.sh"

cd "$source_directory"
if command -v git >/dev/null 2>&1; then
    expected_revision=$(git rev-parse HEAD)
    actual_revision=$(keysearcher_resolve_source_revision)
    if [[ "$actual_revision" != "$expected_revision" ]]; then
        echo "checkout revision mismatch: expected $expected_revision, got $actual_revision" >&2
        exit 1
    fi
    base_version=$(sed -nE \
        's/^project\(keysearcher VERSION ([0-9]+\.[0-9]+\.[0-9]+).*$/\1/p' \
        CMakeLists.txt)
    expected_version="${base_version}+g${expected_revision:0:7}"
    actual_version=$(keysearcher_resolve_worker_version "$actual_revision")
    if [[ "$actual_version" != "$expected_version" ]]; then
        echo "checkout version mismatch: expected $expected_version, got $actual_version" >&2
        exit 1
    fi
else
    echo "Git is unavailable; skipping checkout build identity test case"
fi

temporary_directory=$(mktemp -d)
trap 'rm -rf -- "$temporary_directory"' EXIT
archive_revision=1111111111111111111111111111111111111111
# The archive fixture tests automatic discovery, independently of any source
# revision override inherited from the build or packaging environment.
unset KEYSEARCHER_SOURCE_REVISION
printf '%s\n' 'project(keysearcher VERSION 0.8.3 LANGUAGES CXX)' \
    >"$temporary_directory/CMakeLists.txt"
printf 'node: %s\n' "$archive_revision" \
    >"$temporary_directory/.git_archival.txt"
cd "$temporary_directory"
actual_revision=$(keysearcher_resolve_source_revision)
if [[ "$actual_revision" != "$archive_revision" ]]; then
    echo "archive revision mismatch: expected $archive_revision, got $actual_revision" >&2
    exit 1
fi

actual_version=$(keysearcher_resolve_worker_version "$archive_revision")
if [[ "$actual_version" != "0.8.3+g1111111" ]]; then
    echo "archive worker version was not abbreviated: $actual_version" >&2
    exit 1
fi

KEYSEARCHER_VERSION=0.8.3
actual_version=$(keysearcher_resolve_worker_version "$archive_revision")
if [[ "$actual_version" != "0.8.3" ]]; then
    echo "explicit release version was not preserved: $actual_version" >&2
    exit 1
fi
