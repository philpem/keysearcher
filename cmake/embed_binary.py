#!/usr/bin/env python3
"""Generate one C++ translation unit containing an immutable binary asset."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()

    data = arguments.input.read_bytes()
    rows = []
    for offset in range(0, len(data), 12):
        values = ", ".join(f"0x{value:02x}" for value in data[offset:offset + 12])
        rows.append(f"    {values},")

    source = """/* Generated from the offline Metal library. */
#include \"metal/embedded_library.hpp\"

namespace keysearcher::metal_backend {

const unsigned char kEmbeddedMetalLibrary[] = {
%s
};
const std::size_t kEmbeddedMetalLibrarySize = sizeof(kEmbeddedMetalLibrary);

}  // namespace keysearcher::metal_backend
""" % "\n".join(rows)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(source, encoding="utf-8")


if __name__ == "__main__":
    main()
