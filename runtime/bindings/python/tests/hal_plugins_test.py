# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tests loading HAL plugins into iree.runtime.

Plugins are loaded once per process, so each case runs a new interpreter.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PLUGIN = os.path.realpath(sys.argv[1])


class HalPluginsTest(unittest.TestCase):
    def run_python(self, code, plugins=None, entry_points=()):
        """Runs code with installed entry points, given as function bodies."""
        env = dict(os.environ)
        for name in ("IREE_DYNAMIC_HAL", "IREE_PY_RUNTIME_FLAGS"):
            env.pop(name, None)
        if plugins is not None:
            env["IREE_DYNAMIC_HAL"] = plugins
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for i, body in enumerate(entry_points):
            package = f"plugin_package_{i}"
            Path(directory.name, f"{package}.py").write_text(
                f"def hal_plugins():\n    {body}\n"
            )
            info = Path(directory.name, f"{package}-1.0.dist-info")
            info.mkdir()
            (info / "METADATA").write_text(f"Name: {package}\nVersion: 1.0\n")
            (info / "entry_points.txt").write_text(
                f"[iree.runtime.hal_plugins]\n{package} = {package}:hal_plugins\n"
            )
        env["PYTHONPATH"] = os.pathsep.join([directory.name, env.get("PYTHONPATH", "")])
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_create_device(self):
        code = """
            import os
            os.environ["IREE_PY_RUNTIME_FLAGS"] = "--test_plugin_value=31"
            import iree.runtime as rt
            for name in ("test-plugin", "local-sync"):
                assert rt.query_available_drivers().count(name) == 1
                assert rt.get_driver(name).create_default_device()
        """
        self.run_python(code, plugins=f"test_plugin={PLUGIN}")

    def test_error_on_every_import(self):
        code = """
            for _ in range(2):
                try:
                    import iree.runtime
                except ImportError as e:
                    print(e)
        """
        output = self.run_python(code, plugins=f"test_failure={PLUGIN}")
        self.assertEqual(output.count("test registration failure"), 2, output)
        self.assertEqual(output.count(f"plugin 'test_failure={PLUGIN}'"), 2, output)

    def test_entry_point(self):
        code = """
            import os
            import iree.runtime as rt
            assert rt.query_available_drivers().count("test-plugin") == 1
            print(os.environ["IREE_DYNAMIC_HAL"])
        """
        entry = f"test_plugin={PLUGIN}"
        returns_plugin = f"return [('test_plugin', {PLUGIN!r})]"
        returns_other_path = "return [('test_plugin', '/other')]"
        sets_variable = (
            f"import os; os.environ['IREE_DYNAMIC_HAL'] = {entry!r}; return []"
        )
        for plugins, entry_points in (
            (None, [returns_plugin, "return []"]),
            (None, [returns_other_path, sets_variable]),
            (entry, [returns_plugin]),
            (entry, [returns_other_path]),
        ):
            with self.subTest(plugins=plugins, entry_points=entry_points):
                output = self.run_python(code, plugins, entry_points)
                self.assertEqual(output.strip(), entry)

    def test_entry_point_errors(self):
        code = """
            import os
            for _ in range(2):
                try:
                    import iree.runtime
                except ImportError as e:
                    print(e)
            assert "IREE_DYNAMIC_HAL" not in os.environ
        """
        for body, error in (
            ("raise ValueError('test error')", "ValueError: test error"),
            ("return 1", "TypeError"),
            ("return ['test_plugin']", "ValueError"),
            ("return [('test_plugin', None)]", "TypeError"),
            ("return [('test_plugin', '/a,b')]", "contains a comma"),
            (
                "import iree._runtime_libs._runtime; return []",
                "must not import the native runtime",
            ),
        ):
            with self.subTest(body=body):
                output = self.run_python(code, entry_points=[body])
                self.assertEqual(output.count("plugin_package_0:hal_plugins"), 2)
                self.assertEqual(output.count(error), 2, output)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
