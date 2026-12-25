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

PLUGIN, *TOOLS = (str(Path(arg).resolve()) for arg in sys.argv[1:])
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

    def test_error(self):
        for tool in TOOLS:
            with self.subTest(tool=Path(tool).name):
                result = self.run_tool(tool, f"test_failure={PLUGIN}", "--help")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("test registration failure", result.stderr)
                self.assertIn(f"plugin 'test_failure={PLUGIN}'", result.stderr)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
