# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tests that all tools that use HAL devices load HAL plugins."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

PLUGIN, MISSING_DEPENDENCY_PLUGIN, *TOOLS = (
    str(Path(arg).resolve()) for arg in sys.argv[1:]
)
assert TOOLS


class HalPluginsTest(unittest.TestCase):
    def run_tool(self, tool, plugins, *args):
        env = dict(os.environ, IREE_DYNAMIC_HAL=plugins)
        return subprocess.run(
            [tool, *args], env=env, capture_output=True, text=True, timeout=60
        )

    def test_dump_devices(self):
        for tool in TOOLS:
            with self.subTest(tool=Path(tool).name):
                result = self.run_tool(
                    tool,
                    f"test_plugin={PLUGIN}",
                    "--test_plugin_value=31",
                    "--dump_devices=test-plugin",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--device=test-plugin://", result.stdout)

    def test_no_plugins(self):
        for tool in TOOLS:
            with self.subTest(tool=Path(tool).name):
                result = self.run_tool(tool, "", "--dump_devices=local-sync")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--device=local-sync://", result.stdout)

    def test_errors(self):
        # Reported before flags are parsed, as plugins may define flags.
        for plugins, *errors in (
            ("test_plugin=/no/such/plugin", "/no/such/plugin"),
            (
                f"test_plugin={MISSING_DEPENDENCY_PLUGIN}",
                "iree_hal_test_plugin_missing_dependency",
            ),
            (
                f"test_failure={PLUGIN}",
                "test registration failure",
                f"registering HAL 'test_failure' from '{PLUGIN}'",
            ),
            (f"test_recursion={PLUGIN}", "recursive default driver initialization"),
        ):
            for tool in TOOLS:
                with self.subTest(tool=Path(tool).name, plugins=plugins):
                    result = self.run_tool(tool, plugins, "--help")
                    self.assertEqual(result.returncode, 1, result.stderr)
                    for error in errors:
                        self.assertIn(error, result.stderr)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
