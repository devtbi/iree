# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import threading
import unittest
from unittest import mock
import uuid

import numpy as np

from iree.runtime import plugins, tensor_utils
from iree.runtime.devices import HalDeviceCache
from iree.runtime.drivers import DLDeviceType, DriverData, DriverList, DriverRegistry

DRIVER_PLUGIN = """
from iree.core.plugins import hookimpl
from iree.runtime.drivers import DLDeviceType, DriverData

@hookimpl
def register_runtime_drivers():
    return [DriverData(driver_id="{driver_id}", dlpack_type=DLDeviceType.VULKAN)]
"""

TENSOR_PLUGIN = """
import sys

from iree.core.plugins import hookimpl
from iree.runtime.tensor_utils import from_numpy

def import_tensor(tensor, device, memory_type, memory_access):
    return from_numpy(tensor.values, device, memory_type)

@hookimpl
def add_tensor_importer():
    framework = sys.modules.get("{framework}")
    return {{framework.Tensor: import_tensor}} if framework else {{}}
"""

# DLPack reports the tensor as empty, only the importer knows its values.
FRAMEWORK = """
import numpy as np

class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def __dlpack_device__(self):
        return (1, 0)

    def __dlpack__(self, **kwargs):
        return np.zeros(0, dtype=np.float32).__dlpack__()
"""


class PluginTestCase(unittest.TestCase):
    """Runs each test like a new process, with its own installed packages."""

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.site = Path(temp_dir.name)
        self.suffix = uuid.uuid4().hex
        self.addCleanup(self.forgetModules)
        self.addCleanup(sys.path.remove, temp_dir.name)
        sys.path.insert(0, temp_dir.name)

        plugins.get_plugin_manager.cache_clear()
        self.addCleanup(plugins.get_plugin_manager.cache_clear)
        for patch in (
            mock.patch.dict(DriverRegistry._registry),
            mock.patch.dict(DriverRegistry._dlpack_to_driver_map),
            mock.patch.object(DriverRegistry, "_plugins_loaded", False),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def forgetModules(self):
        for name in [name for name in sys.modules if name.endswith(self.suffix)]:
            del sys.modules[name]
        importlib.invalidate_caches()

    def writeModule(self, name, source):
        module = f"{name}_{self.suffix}"
        (self.site / f"{module}.py").write_text(textwrap.dedent(source))
        importlib.invalidate_caches()
        return module

    def install(self, name, source):
        """Installs a package with one plugin module and returns the module name."""
        module = self.writeModule(name, source)
        dist_info = self.site / f"{module}-1.0.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {module}\nVersion: 1.0\n"
        )
        (dist_info / "entry_points.txt").write_text(
            f"[iree.runtime.plugins]\n{name} = {module}\n"
        )
        return module


class DriverPluginTest(PluginTestCase):
    def testRegistersDriver(self):
        module = self.install("example", DRIVER_PLUGIN.format(driver_id="example"))
        self.assertNotIn(module, sys.modules)
        driver = DriverRegistry.get_driver("example")
        self.assertIn(module, sys.modules)
        self.assertEqual(driver.get_dltype(), DLDeviceType.VULKAN)
        self.assertIn(driver, DriverRegistry.get_drivers())
        self.assertIs(
            DriverRegistry.get_any_driver_for_dltype(DLDeviceType.VULKAN), driver
        )

    def testEachUseLoadsPlugins(self):
        uses = {
            "get_driver": lambda: DriverRegistry.get_driver("local-task"),
            "get_drivers": DriverRegistry.get_drivers,
            "get_any_driver_for_dltype": lambda: (
                DriverRegistry.get_any_driver_for_dltype(DLDeviceType.CPU)
            ),
            "register_driver": lambda: DriverRegistry.register_driver(DriverList.CPU),
        }
        self.install("example", DRIVER_PLUGIN.format(driver_id="example"))
        for name, use in uses.items():
            with self.subTest(use=name):
                DriverRegistry._plugins_loaded = False
                DriverRegistry._registry.pop("example", None)
                use()
                self.assertIn("example", DriverRegistry._registry)

    def testCallsHookOnce(self):
        module = self.install(
            "counter",
            """
            from iree.core.plugins import hookimpl

            calls = []

            @hookimpl
            def register_runtime_drivers():
                calls.append(None)
                return []
            """,
        )
        for _ in range(3):
            DriverRegistry.get_driver("local-task")
        self.assertEqual(len(sys.modules[module].calls), 1)

    def testPluginReplacesDriverInIree(self):
        self.install("example", DRIVER_PLUGIN.format(driver_id="vulkan"))
        self.assertIsNot(DriverRegistry.get_driver("vulkan"), DriverList.VULKAN)

    def testExplicitDriverReplacesPlugin(self):
        # Even if the call is the first use of the registry.
        self.install("example", DRIVER_PLUGIN.format(driver_id="example"))
        driver = DriverData(driver_id="example", dlpack_type=DLDeviceType.VULKAN)
        DriverRegistry.register_driver(driver)
        self.assertIs(DriverRegistry.get_driver("example"), driver)
        self.assertIs(
            DriverRegistry.get_any_driver_for_dltype(DLDeviceType.VULKAN), driver
        )

    # Uses the registry in the module and in the hook, while the plugins are loaded.
    REGISTRY_PLUGIN = """
        from iree.core.plugins import hookimpl
        from iree.runtime.devices import HalDeviceCache
        from iree.runtime.drivers import DLDeviceType, DriverData, DriverRegistry

        def create_driver(name):
            HalDeviceCache.get_default(DriverRegistry.get_driver("local-task"))
            return DriverData(driver_id=name, dlpack_type=DLDeviceType.NONE)

        @hookimpl
        def register_runtime_drivers():
            return [create_driver("from-hook")]

        DriverRegistry.register_driver(create_driver("from-module"))
        """

    def testPluginUsesRegistry(self):
        self.install("example", self.REGISTRY_PLUGIN)
        names = [driver.get_id() for driver in DriverRegistry.get_drivers()]
        self.assertEqual(names[-2:], ["from-module", "from-hook"])

    def testImportedPluginUsesRegistry(self):
        # The import of the module is the first use of the registry.
        importlib.import_module(self.install("example", self.REGISTRY_PLUGIN))
        names = [driver.get_id() for driver in DriverRegistry.get_drivers()]
        self.assertEqual(sorted(names[-2:]), ["from-hook", "from-module"])

    def testFailingHookRegistersNothing(self):
        failing = self.install(
            "failing",
            """
            from iree.core.plugins import hookimpl
            from iree.runtime.drivers import DLDeviceType, DriverData

            error = KeyError("missing setting")

            class FailingDriver(DriverData):
                def get_dltype(self):
                    if error:
                        raise error
                    return self.dlpack_type

            @hookimpl
            def register_runtime_drivers():
                yield DriverData(driver_id="first", dlpack_type=DLDeviceType.NONE)
                yield FailingDriver(driver_id="second", dlpack_type=DLDeviceType.NONE)
            """,
        )
        self.install("example", DRIVER_PLUGIN.format(driver_id="example"))
        before = dict(DriverRegistry._registry)
        # Each use reports the error, as something else than an unknown driver.
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "drivers of a plugin") as error:
                DriverRegistry.get_driver("local-task")
            self.assertIsInstance(error.exception.__cause__, KeyError)
            self.assertEqual(DriverRegistry._registry, before)
        sys.modules[failing].error = None
        for name in ("first", "second", "example"):
            self.assertEqual(DriverRegistry.get_driver(name).get_id(), name)

    def testBrokenPluginIsSkipped(self):
        self.install("broken", "raise ImportError('no such library')")
        self.install("example", DRIVER_PLUGIN.format(driver_id="example"))
        with self.assertWarnsRegex(UserWarning, "broken = .*no such library"):
            DriverRegistry.get_driver("example")

    def testThreads(self):
        self.install(
            "slow", "import time\ntime.sleep(0.2)" + DRIVER_PLUGIN.format(driver_id="a")
        )
        self.install("example", DRIVER_PLUGIN.format(driver_id="b"))
        barrier = threading.Barrier(8)
        drivers = []

        def use_registry():
            barrier.wait()
            drivers.append(
                (DriverRegistry.get_driver("a"), DriverRegistry.get_driver("b"))
            )

        self.runThreads([use_registry] * 8)
        self.assertEqual(len(drivers), 8)
        for a, b in drivers:
            self.assertIs(a, drivers[0][0])
            self.assertIs(b, drivers[0][1])

    def testPluginIsImportedInAnotherThread(self):
        # One thread holds the import lock of the module and needs the registry, the
        # other one loads the plugins and needs the module.
        importing = threading.Event()
        loading = threading.Event()
        test_module = type(sys)(f"events_{self.suffix}")
        setattr(test_module, "importing", importing)
        setattr(test_module, "loading", loading)
        sys.modules[test_module.__name__] = test_module
        module = self.install(
            "example",
            DRIVER_PLUGIN.format(driver_id="example")
            + textwrap.dedent(
                f"""
                from {test_module.__name__} import importing, loading
                from iree.runtime.drivers import DriverRegistry

                importing.set()
                loading.wait(10)
                DriverRegistry.get_driver("local-task")
                """
            ),
        )
        create_plugin_manager = plugins.create_plugin_manager

        def load_plugins(*args):
            loading.set()
            return create_plugin_manager(*args)

        def use_registry():
            importing.wait(10)
            self.assertEqual(DriverRegistry.get_driver("example").get_id(), "example")

        with mock.patch.object(plugins, "create_plugin_manager", load_plugins):
            self.runThreads([lambda: importlib.import_module(module), use_registry])

    def runThreads(self, targets):
        errors = []

        def run(target):
            try:
                target()
            except BaseException as e:
                errors.append(e)

        threads = [
            threading.Thread(target=run, args=(target,), daemon=True)
            for target in targets
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
            self.assertFalse(thread.is_alive(), "Deadlock")
        self.assertEqual(errors, [])


class TensorPluginTest(PluginTestCase):
    def setUp(self):
        super().setUp()
        self.device = HalDeviceCache.get_default(DriverList.CPU)

    def testImportsTensor(self):
        framework = self.writeModule("framework", FRAMEWORK)
        self.install("example", TENSOR_PLUGIN.format(framework=framework))
        # The plugin is loaded before the framework.
        array = np.array([1, 2], dtype=np.float32)
        tensor_utils.from_any(array, self.device)
        self.assertNotIn(framework, sys.modules)

        tensor = importlib.import_module(framework).Tensor([1, 2, 3])
        imported = tensor_utils.from_any(tensor, self.device)
        np.testing.assert_array_equal(imported.numpy(), [1, 2, 3])

    def testImportsSubclass(self):
        # The importer of the subclass is preferred to the one for all arrays.
        module = self.install(
            "example",
            """
            import numpy as np
            from iree.core.plugins import hookimpl
            from iree.runtime.tensor_utils import from_numpy

            class Array(np.ndarray):
                pass

            def import_array(array, device, memory_type, memory_access):
                return from_numpy(np.asarray(array) + 1, device, memory_type)

            @hookimpl
            def add_tensor_importer():
                return {Array: import_array}
            """,
        )
        array = np.array([1, 2], dtype=np.float32)
        imported = tensor_utils.from_any(array, self.device)
        np.testing.assert_array_equal(imported.numpy(), [1, 2])
        array = array.view(sys.modules[module].Array)
        imported = tensor_utils.from_any(array, self.device)
        np.testing.assert_array_equal(imported.numpy(), [2, 3])

    def testRejectsSecondImporter(self):
        self.install(
            "example",
            """
            import numpy as np
            from iree.core.plugins import hookimpl

            @hookimpl
            def add_tensor_importer():
                return {np.ndarray: None}
            """,
        )
        with self.assertRaisesRegex(
            ValueError, "tensor importer <class 'numpy.ndarray'>"
        ):
            tensor_utils.from_any(np.zeros(2, dtype=np.float32), self.device)


class ImportTest(unittest.TestCase):
    def testRuntimeDoesNotNeedCore(self):
        # Code that uses neither plugins nor compile results works without it.
        code = """
            import sys
            for name in ("iree.core", "pluggy", "dacite"):
                sys.modules[name] = None
            import numpy as np
            import iree.runtime
            device = iree.runtime.get_device("local-sync")
            array = iree.runtime.asdevicearray(device, np.ones(4, dtype=np.float32))
            iree.runtime.DeviceTensor(array._buffer_view, device).numpy()
            """
        subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True)

    def testRuntimeDoesNotImportTorch(self):
        # Neither if it is installed nor to find out whether it is.
        code = """
            import sys
            class RejectTorch:
                def find_spec(name, path, target=None):
                    assert name != "torch"
            sys.meta_path.insert(0, RejectTorch)
            import numpy as np
            import iree.runtime
            import iree.runtime.model_loading
            from iree.runtime.tensor_utils import from_any
            device = iree.runtime.get_device("local-sync")
            from_any(np.ones(4, dtype=np.float32), device).numpy()
            """
        subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True)


if __name__ == "__main__":
    unittest.main()
