#!/usr/bin/env python3
"""Regression tests for Xilinx programmer discovery and container isolation."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROGRAMMER = REPOSITORY_ROOT / "scripts" / "program-xilinx-fpga.sh"


class ProgrammerFixture:
    """Create isolated sysfs, USB-device and Docker-command fixtures."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.sysfs = root / "sysfs"
        self.devices = root / "devices"
        self.sysfs.mkdir()
        self.devices.mkdir()
        self.bitfile = root / "image.bit"
        self.bitfile.write_bytes(b"qualified test image\n")
        self.digest = hashlib.sha256(self.bitfile.read_bytes()).hexdigest()
        self.docker_log = root / "docker-arguments"
        self.docker = root / "docker"
        self.docker.write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' \"$@\" > \"$KEYSEARCHER_DOCKER_LOG\"\n",
            encoding="utf-8",
        )
        self.docker.chmod(0o755)

    def add_cable(self, name: str, bus: int, device: int, serial: str) -> Path:
        cable = self.sysfs / name
        cable.mkdir()
        attributes = {
            "idVendor": "03fd\n",
            "idProduct": "0008\n",
            "busnum": f"{bus}\n",
            "devnum": f"{device}\n",
            "serial": f"{serial}\n",
        }
        for attribute, value in attributes.items():
            (cable / attribute).write_text(value, encoding="ascii")
        device_path = self.devices / f"{bus:03d}" / f"{device:03d}"
        device_path.parent.mkdir(exist_ok=True)
        device_path.touch()
        return device_path

    def environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment.update(
            {
                "KEYSEARCHER_SYSFS_USB_ROOT": str(self.sysfs),
                "KEYSEARCHER_USB_DEVICE_ROOT": str(self.devices),
                "KEYSEARCHER_DOCKER": str(self.docker),
                "KEYSEARCHER_DOCKER_LOG": str(self.docker_log),
                "KEYSEARCHER_PROGRAMMER_LOCK": str(self.root / "program.lock"),
            }
        )
        return environment

    def run(self, *, digest: str | None = None,
            environment: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(PROGRAMMER), str(self.bitfile), digest or self.digest,
             "example/ise:test"],
            env=environment or self.environment(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )


class ProgramXilinxFpgaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.fixture = ProgrammerFixture(Path(self.temporary_directory.name))

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_programs_discovered_cable_with_restricted_container(self) -> None:
        device_path = self.fixture.add_cable("1-2", 1, 7, "cable-a")

        result = self.fixture.run()

        self.assertEqual(result.returncode, 0, result.stderr)
        arguments = self.fixture.docker_log.read_text(encoding="utf-8").splitlines()
        self.assertIn(f"{device_path}:{device_path}", arguments)
        self.assertIn("example/ise:test", arguments)
        self.assertIn("none", arguments)
        self.assertIn("ALL", arguments)
        self.assertIn("no-new-privileges", arguments)
        self.assertTrue(any("dst=/work/image.bit,readonly" in item
                            for item in arguments))

    def test_rejects_bitfile_with_wrong_digest_before_docker(self) -> None:
        self.fixture.add_cable("1-2", 1, 7, "cable-a")

        result = self.fixture.run(digest="0" * 64)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assertFalse(self.fixture.docker_log.exists())

    def test_requires_serial_when_identical_cables_are_ambiguous(self) -> None:
        self.fixture.add_cable("1-2", 1, 7, "cable-a")
        selected = self.fixture.add_cable("1-3", 1, 8, "cable-b")

        ambiguous = self.fixture.run()
        environment = self.fixture.environment()
        environment["KEYSEARCHER_XILINX_USB_SERIAL"] = "cable-b"
        selected_result = self.fixture.run(environment=environment)

        self.assertNotEqual(ambiguous.returncode, 0)
        self.assertIn("more than one", ambiguous.stderr)
        self.assertEqual(selected_result.returncode, 0, selected_result.stderr)
        arguments = self.fixture.docker_log.read_text(encoding="utf-8").splitlines()
        self.assertIn(f"{selected}:{selected}", arguments)


if __name__ == "__main__":
    unittest.main()
