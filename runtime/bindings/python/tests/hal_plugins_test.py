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

PLUGIN, MISSING_DEPENDENCY_PLUGIN = map(os.path.realpath, sys.argv[1:3])


class HalPluginsTest(unittest.TestCase):
    def run_python(self, code, plugins=None, entry_points=()):
        """Runs code with installed entry points, given as function bodies."""
        env = dict(os.environ)
        for name in ("IREE_DYNAMIC_HAL", "IREE_PY_RUNTIME", "IREE_PY_RUNTIME_FLAGS"):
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

    def test_no_plugins(self):
        code = """
            import iree.runtime as rt
            assert rt.get_driver("local-sync").create_default_device()
        """
        for plugins in (None, ""):
            with self.subTest(plugins=plugins):
                self.run_python(code, plugins)

    def test_create_device(self):
        # The variable is read once.
        code = f"""
            import ctypes
            import importlib
            import os
            os.environ["IREE_PY_RUNTIME_FLAGS"] = "--test_plugin_value=31"
            import iree.runtime as rt
            assert rt.get_driver("test-plugin").create_default_device()
            os.environ["IREE_DYNAMIC_HAL"] = "test_plugin=/no/such/plugin"
            importlib.reload(rt)
            for name in ("test-plugin", "local-sync"):
                assert rt.query_available_drivers().count(name) == 1
                assert rt.get_driver(name).create_default_device()
            plugin = ctypes.CDLL({PLUGIN!r})
            assert plugin.iree_hal_test_plugin_registration_count() == 1
        """
        self.run_python(code, plugins=f"test_plugin={PLUGIN}")

    def test_other_runtime(self):
        # A copy of the runtime whose symbols are global in the process.
        code = """
            import ctypes
            import importlib.util
            import shutil
            import tempfile
            runtime = importlib.util.find_spec("iree._runtime_libs._runtime").origin
            with tempfile.NamedTemporaryFile(suffix=".so") as other:
                shutil.copyfile(runtime, other.name)
                ctypes.CDLL(other.name, mode=ctypes.RTLD_GLOBAL)
            try:
                import iree.runtime
            except ImportError as e:
                print(e)
        """
        self.assertEqual(self.run_python(code), "")
        output = self.run_python(code, plugins=f"test_plugin={PLUGIN}")
        self.assertIn("another runtime owns global HAL or flag symbols", output)

    def test_error_on_every_import(self):
        code = """
            for _ in range(2):
                try:
                    import iree.runtime
                except ImportError as e:
                    print(e)
        """
        for plugins, *errors in (
            ("test_plugin=/no/such/plugin", "/no/such/plugin"),
            (
                f"missing={PLUGIN}",
                "symbol 'iree_hal_missing_driver_module_register'",
            ),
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
            with self.subTest(plugins=plugins):
                output = self.run_python(code, plugins)
                for error in errors:
                    self.assertEqual(output.count(error), 2, output)

    def test_entry_point(self):
        code = """
            import os
            os.environ["IREE_PY_RUNTIME_FLAGS"] = "--test_plugin_value=31"
            import iree.runtime as rt
            assert rt.query_available_drivers().count("test-plugin") == 1
            assert rt.get_driver("test-plugin").create_default_device()
            print(os.environ["IREE_DYNAMIC_HAL"])
        """
        entry = f"test_plugin={PLUGIN}"
        returns_plugin = f"return [('test_plugin', {PLUGIN!r})]"
        sets_variable = (
            f"import os; os.environ['IREE_DYNAMIC_HAL'] = {entry!r}; return []"
        )
        for plugins, entry_points in (
            (None, [returns_plugin, "return []"]),
            (None, [f"yield 'test_plugin', {PLUGIN!r}"]),
            (None, [returns_plugin, returns_plugin]),
            (None, [returns_plugin, sets_variable]),
            (entry, [returns_plugin]),
        ):
            with self.subTest(plugins=plugins, entry_points=entry_points):
                output = self.run_python(code, plugins, entry_points)
                self.assertEqual(output.strip(), entry)

    def test_conflicting_paths(self):
        code = """
            try:
                import iree.runtime
            except ImportError as e:
                print(e)
        """
        other = os.path.realpath(sys.executable)
        returns_other_path = f"return [('test_plugin', {other!r})]"
        output = self.run_python(code, f"test_plugin={PLUGIN}", [returns_other_path])
        self.assertIn(
            f"HAL id 'test_plugin' has conflicting paths '{PLUGIN}' and '{other}'",
            output,
        )

    def test_entry_point_errors(self):
        code = """
            import os
            for _ in range(2):
                try:
                    import iree.runtime
                except (ImportError, TypeError, ValueError) as e:
                    print(f"{type(e).__name__}: {e}")
            assert "IREE_DYNAMIC_HAL" not in os.environ
        """
        imports_runtime = "import iree._runtime_libs._runtime"
        for body, error in (
            ("raise ValueError('test error')", "failed: test error"),
            ("return 1", "failed: 'int' object is not iterable"),
            ("return ['ab']", "must return (id, path) pairs, got 'ab'"),
            ("return [('test_plugin',)]", "must return (id, path) pairs"),
            ("return [('', '/a')]", "returned an invalid request"),
            ("return [('test_plugin', None)]", "returned an invalid request"),
            ("return [('test_plugin', '')]", "returned an invalid request"),
            ("return [('test_plugin', '/a,b')]", "contains a comma"),
            (f"{imports_runtime}; return []", "imported the native runtime"),
            (f"{imports_runtime}; yield 'a', '/a'", "imported the native runtime"),
        ):
            with self.subTest(body=body):
                output = self.run_python(code, entry_points=[body])
                self.assertEqual(output.count("entry point 'plugin_package_0'"), 2)
                self.assertEqual(output.count(error), 2, output)


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
