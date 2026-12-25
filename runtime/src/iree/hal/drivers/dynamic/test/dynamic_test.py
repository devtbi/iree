# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tests loading HAL plugins named by IREE_DYNAMIC_HAL.

Plugins are loaded once per process, so each case runs the host program.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HOST, PLUGIN, MISSING_DEPENDENCY_PLUGIN = (
    str(Path(arg).resolve()) for arg in sys.argv[1:4]
)


class DynamicTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def run_host(self, plugins, *args):
        env = dict(os.environ)
        env.pop("IREE_DYNAMIC_HAL", None)
        if plugins is not None:
            env["IREE_DYNAMIC_HAL"] = plugins
        return subprocess.run(
            [HOST, *args], env=env, capture_output=True, text=True, timeout=60
        )

    def assert_drivers(self, plugins, drivers):
        result = self.run_host(plugins)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), drivers)

    def assert_error(self, plugins, *messages):
        result = self.run_host(plugins)
        self.assertEqual(result.returncode, 1, result.stderr)
        for message in messages:
            self.assertIn(message, result.stderr)

    def test_no_plugins(self):
        for plugins in (None, ""):
            with self.subTest(plugins=plugins):
                self.assert_drivers(plugins, ["local-sync"])

    def test_create_device(self):
        result = self.run_host(
            f"test_plugin={PLUGIN}", "--driver=test-plugin", "--test_plugin_value=31"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), ["local-sync", "test-plugin"])

    def test_repeated_plugin_is_loaded_once(self):
        link = self.directory / "link.so"
        link.symlink_to(PLUGIN)
        self.assert_drivers(
            f"test_plugin={PLUGIN},test_plugin={link},test_plugin={PLUGIN}",
            ["local-sync", "test-plugin"],
        )

    def test_unusual_path(self):
        path = self.directory / "with space=and equals.so"
        shutil.copyfile(PLUGIN, path)
        self.assert_drivers(f"test_plugin={path}", ["local-sync", "test-plugin"])

    def test_invalid_entry(self):
        for entry in ("path", "=path", "test_plugin=", "not-an-id=path", ""):
            with self.subTest(entry=entry):
                self.assert_error(
                    f"test_plugin={PLUGIN},{entry}", f"invalid HAL plugin '{entry}'"
                )

    def test_missing_library(self):
        path = self.directory / "missing.so"
        self.assert_error(f"test_plugin={path}", f"not found at '{path}'")

    def test_invalid_library(self):
        path = self.directory / "invalid.so"
        path.write_text("not a library")
        self.assert_error(
            f"test_plugin={path}", "failed to load HAL plugin 'test_plugin'", str(path)
        )

    def test_missing_dependency(self):
        self.assert_error(
            f"test_plugin={MISSING_DEPENDENCY_PLUGIN}",
            "failed to load HAL plugin 'test_plugin'",
            "iree_hal_test_plugin_missing_dependency",
        )

    def test_missing_registration_function(self):
        self.assert_error(
            f"other={PLUGIN}", "does not export iree_hal_other_driver_module_register"
        )

    def test_registration_failure(self):
        self.assert_error(
            f"test_failure={PLUGIN}",
            "test registration failure",
            "registering HAL plugin 'test_failure=",
        )

    def test_conflicting_paths(self):
        path = self.directory / "copy.so"
        shutil.copyfile(PLUGIN, path)
        self.assert_error(
            f"test_plugin={PLUGIN},test_plugin={path}",
            "HAL plugin 'test_plugin' has two paths",
        )

    def test_driver_name_collision(self):
        self.assert_error(
            f"test_plugin={PLUGIN},test_collision={PLUGIN}",
            "driver 'test-plugin' already exists",
            "registering HAL plugin 'test_collision=",
        )


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
