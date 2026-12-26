# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tests loading HAL plugins named by IREE_DYNAMIC_HAL.

Plugins are loaded once per process, so each case runs the host program, which
exits with the status code of the registration.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HOST, FIXTURE, SHARED = (str(Path(arg).resolve()) for arg in sys.argv[1:4])
del sys.argv[1:4]


class DynamicHalTest(unittest.TestCase):
    def run_host(
        self, request=None, *, code=0, mode="load", behavior="", library=FIXTURE
    ):
        env = dict(os.environ, FIXTURE_LIBRARY=library, FIXTURE_BEHAVIOR=behavior)
        env.pop("IREE_DYNAMIC_HAL", None)
        if request is not None:
            env["IREE_DYNAMIC_HAL"] = request
        result = subprocess.run(
            [HOST, mode], env=env, capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        if code:
            self.assertIn("drivers=1", result.stdout.split())
        return result

    def test_load_repeated_and_live_objects(self):
        result = self.run_host(f"fixture={FIXTURE}")
        self.assertIn("drivers=2", result.stdout.split())
        self.assertIn("registrations=1 flag=29", result.stdout.splitlines())
        self.assertIn(
            "lifetime=balanced executable=balanced", result.stdout.splitlines()
        )

    def test_concurrent_initialization(self):
        result = self.run_host(f"fixture={FIXTURE}", mode="concurrent")
        self.assertIn("thread_failures=0", result.stdout.split())
        self.assertIn("registrations=1", result.stdout.split())

    def test_unset_and_empty_snapshot(self):
        for request in (None, ""):
            with self.subTest(request=request):
                result = self.run_host(request)
                self.assertIn("drivers=1", result.stdout.split())
                self.assertIn("mapped=0", result.stdout.split())

    def test_syntax_errors_open_no_images(self):
        for request in (
            "invalid",
            "=path",
            "fixture=",
            "bad-id=path",
            "3id=path",
            ",",
            f",fixture={FIXTURE}",
            f"fixture={FIXTURE},",
            f"fixture={FIXTURE},broken",
        ):
            with self.subTest(request=request):
                result = self.run_host(request, code=3)
                self.assertIn("mapped=0", result.stdout.split())

    def test_missing_path(self):
        result = self.run_host("fixture=/no/such/plugin", code=5)
        self.assertIn("/no/such/plugin", result.stderr)
        self.assertIn("mapped=0", result.stdout.split())

    def test_invalid_library_reports_path_and_loader_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.so"
            path.write_text("not a dynamic library")
            result = self.run_host(f"fixture={path}", code=14, library=str(path))
            self.assertIn(str(path), result.stderr)
            self.assertIn("mapped=0", result.stdout.split())

    def test_missing_symbol_retains_opened_image_without_registration(self):
        result = self.run_host(f"fixture={FIXTURE},missing={FIXTURE}", code=5)
        self.assertIn("missing", result.stderr)
        self.assertIn("mapped=1", result.stdout.split())
        self.assertIn("registrations=0 flag=29", result.stdout.splitlines())

    def test_registration_failure_is_atomic_and_permanent(self):
        result = self.run_host(f"fixture={FIXTURE}", code=10, behavior="fail")
        self.assertIn("deliberate registration failure", result.stderr)
        self.assertIn(f"registering HAL 'fixture' from '{FIXTURE}'", result.stderr)
        self.assertIn("registrations=1 flag=29", result.stdout.splitlines())
        self.assertIn("mapped=1", result.stdout.split())

    def test_concurrent_failure_is_shared(self):
        result = self.run_host(
            f"fixture={FIXTURE}", code=10, mode="concurrent", behavior="fail"
        )
        self.assertIn("thread_failures=8", result.stdout.split())
        self.assertIn("registrations=1", result.stdout.split())

    def test_recursive_initialization_fails_without_deadlock(self):
        result = self.run_host(f"fixture={FIXTURE}", code=9, behavior="recursive")
        self.assertIn("recursive", result.stderr)
        self.assertIn("registrations=1", result.stdout.split())

    def test_constructor_recursion_is_terminal(self):
        result = self.run_host(f"fixture={FIXTURE}", code=9, behavior="constructor")
        self.assertIn("recursive", result.stderr)
        self.assertIn("registrations=0", result.stdout.split())

    def test_resolving_all_paths_precedes_opening(self):
        result = self.run_host(f"fixture={FIXTURE},missing=/no/such/plugin", code=5)
        self.assertIn("mapped=0", result.stdout.split())

    def test_multiple_ids_can_share_one_image(self):
        result = self.run_host(f"fixture={FIXTURE},alias={FIXTURE}")
        self.assertIn("registrations=2", result.stdout.split())

    def test_duplicate_names_fail_atomically(self):
        result = self.run_host(f"fixture={FIXTURE},collision={FIXTURE}", code=6)
        self.assertIn("registrations=2", result.stdout.split())

    def test_destination_collision_can_retry_another_registry(self):
        result = self.run_host(f"fixture={FIXTURE}", mode="collision")
        self.assertIn("adding the drivers of the HAL plugins", result.stderr)
        self.assertIn("retry_drivers=2", result.stdout.split())
        self.assertIn("registrations=1", result.stdout.split())

    def test_canonical_duplicates_register_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            alias = Path(tmp) / "alias.so"
            alias.symlink_to(FIXTURE)
            result = self.run_host(
                f"fixture={FIXTURE},fixture={alias},fixture={FIXTURE}"
            )
            self.assertIn("registrations=1", result.stdout.split())

    def test_conflicting_id_opens_neither_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "other.so"
            shutil.copyfile(FIXTURE, other)
            result = self.run_host(f"fixture={FIXTURE},fixture={other}", code=6)
            self.assertIn("mapped=0", result.stdout.split())

    def test_path_with_spaces_and_equals(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plugin space=value.so"
            shutil.copyfile(FIXTURE, path)
            result = self.run_host(f"fixture={path}", library=str(path))
            self.assertIn("lifetime=balanced", result.stdout.split())

    def test_local_runtime_image_is_promoted(self):
        env = dict(
            os.environ, IREE_DYNAMIC_HAL=f"fixture={FIXTURE}", FIXTURE_LIBRARY=FIXTURE
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import ctypes,sys; "
                "lib=ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_LOCAL); "
                "lib.host_probe.argtypes=[ctypes.c_char_p]; "
                "sys.exit(lib.host_probe(b'load'))",
                SHARED,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("lifetime=balanced", result.stdout.split())

    def test_second_runtime_owner_is_rejected_before_opening_plugin(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "second-runtime.so"
            shutil.copyfile(SHARED, other)
            env = dict(
                os.environ,
                IREE_DYNAMIC_HAL=f"fixture={FIXTURE}",
                FIXTURE_LIBRARY=FIXTURE,
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    """
import ctypes
import os
import sys

first = ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
second = ctypes.CDLL(sys.argv[2], mode=ctypes.RTLD_LOCAL)
# Resolve the second loader directly so ELF interposition cannot call the first.
second.iree_hal_driver_registry_default.restype = ctypes.c_void_p
second.iree_hal_register_dynamic_drivers.argtypes = [ctypes.c_void_p]
second.iree_hal_register_dynamic_drivers.restype = ctypes.c_void_p
second.iree_status_consume_code.argtypes = [ctypes.c_void_p]
status = second.iree_hal_register_dynamic_drivers(
    second.iree_hal_driver_registry_default()
)
second.iree_status_format.argtypes = [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)
]
second.iree_status_format.restype = ctypes.c_bool
length = ctypes.c_size_t()
second.iree_status_format(status, 0, None, ctypes.byref(length))
message = ctypes.create_string_buffer(length.value + 1)
second.iree_status_format(status, len(message), message, ctypes.byref(length))
print(message.value.decode())
code = second.iree_status_consume_code(status)
try:
    ctypes.CDLL(sys.argv[3], mode=os.RTLD_NOLOAD)
except OSError:
    print('mapped=0')
else:
    print('mapped=1')
sys.exit(code)
""",
                    SHARED,
                    str(other),
                    FIXTURE,
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
            self.assertIn("mapped=0", result.stdout.split())
            self.assertRegex(
                result.stdout,
                "symbols must have one runtime owner|another runtime owns global HAL or flag symbols",
            )

    def test_fixture_defines_no_common_runtime_symbols(self):
        nm_args = (
            ["nm", "-gU"]
            if sys.platform == "darwin"
            else ["nm", "-g", "--defined-only"]
        )

        def symbols(path):
            output = subprocess.check_output([*nm_args, path], text=True)
            return {line.split()[-1] for line in output.splitlines() if line.split()}

        overlap = symbols(HOST) & symbols(FIXTURE)
        self.assertFalse(overlap, sorted(overlap))


if __name__ == "__main__":
    unittest.main()
