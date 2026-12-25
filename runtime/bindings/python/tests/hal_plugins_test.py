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
import textwrap
import unittest

PLUGIN = os.path.realpath(sys.argv[1])


class HalPluginsTest(unittest.TestCase):
    def run_python(self, code, plugins=None):
        env = dict(os.environ)
        for name in ("IREE_DYNAMIC_HAL", "IREE_PY_RUNTIME_FLAGS"):
            env.pop(name, None)
        if plugins is not None:
            env["IREE_DYNAMIC_HAL"] = plugins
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


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
