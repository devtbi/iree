# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import gc
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

import iree.compiler
from iree.core.config import CompileConfig
from iree.core.result import CompileResult
import iree.runtime as rt
from iree.runtime.devices import HalDeviceCache
from iree.runtime.drivers import DriverList
from iree.runtime.exceptions import ModelRuntimeError
from iree.runtime.model_loading import (
    create_model_runtime,
    get_model_function_names,
)
from iree.runtime.model_runtime import ModelRuntime, default_device
from iree.runtime.tensor_utils import from_any
import numpy as np

DOUBLE_MODEL = """
func.func @main(%input: tensor<4xf32>) -> tensor<4xf32> {
  %result = arith.addf %input, %input : tensor<4xf32>
  return %result : tensor<4xf32>
}
"""

SCALE_BY_PARAMETER_MODEL = """
util.global private @scale = #flow.parameter.named<"encoded"::"scale"> : tensor<4xf32>
func.func @main(%input: tensor<4xf32>) -> tensor<4xf32> {
  %scale = util.global.load @scale : tensor<4xf32>
  %result = arith.mulf %input, %scale : tensor<4xf32>
  return %result : tensor<4xf32>
}
"""

INPUT = np.ones(4, dtype=np.float32)


def compile_model(source: str, path: Path) -> Path:
    module = iree.compiler.compile_str(
        source, target_backends=iree.compiler.core.DEFAULT_TESTING_BACKENDS
    )
    assert module is not None
    path.write_bytes(module)
    return path


class ModelTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp_dir.cleanup)
        # The models are mapped to memory until nothing refers to them.
        cls.addClassCleanup(gc.collect)
        cls.directory = Path(temp_dir.name).resolve()
        cls.double_model = compile_model(DOUBLE_MODEL, cls.directory / "double.vmfb")
        cls.scale_model = compile_model(
            SCALE_BY_PARAMETER_MODEL, cls.directory / "scale.vmfb"
        )
        cls.parameters = cls.directory / "parameters.irpa"
        rt.save_archive_file(
            {"scale": np.array([1, 2, 3, 4], dtype=np.float32)}, cls.parameters
        )


class ModelRuntimeTest(ModelTestCase):
    def createRuntime(self, model, **kwargs):
        return ModelRuntime(model, rt.Config("local-task"), **kwargs)

    def testFunctionNames(self):
        runtime = self.createRuntime(self.double_model)
        self.assertEqual(runtime.get_function_names(), ["main", "__init"])

    def testDevice(self):
        config = rt.Config("local-task")
        runtime = ModelRuntime(self.double_model, config)
        self.assertIs(runtime.config, config)
        self.assertIs(runtime.device, config.device)
        self.assertEqual(runtime.devices, (config.device,))
        self.assertIs(runtime.driver, DriverList.CPU)

    def testDefaultDevice(self):
        device = default_device("local-sync")
        self.assertIs(default_device(DriverList.CPU_SYNC), device)
        self.assertIsNot(default_device("local-task"), device)
        with self.assertRaisesRegex(KeyError, "'unknown' not found"):
            default_device("unknown")

    def testUnknownFunction(self):
        runtime = self.createRuntime(self.double_model)
        with self.assertRaisesRegex(
            ModelRuntimeError,
            r"'missing' not found .*Available functions: \['main', '__init'\]",
        ):
            runtime.get_function_by_name("missing")

    def testEntryFunction(self):
        runtime = self.createRuntime(self.double_model, entry_function_name="main")
        result = runtime.get_entry_function()(INPUT)
        np.testing.assert_array_equal(result.numpy(), [2, 2, 2, 2])

    def testEntryFunctionRequiresName(self):
        runtime = self.createRuntime(self.double_model)
        with self.assertRaisesRegex(ModelRuntimeError, "No entry function name"):
            runtime.get_entry_function()

    def testLoadAndCall(self):
        for model in (self.double_model, self.double_model.read_bytes()):
            with self.subTest(type=type(model)):
                main = self.createRuntime(model).get_function_by_name("main")
                np.testing.assert_array_equal(main(INPUT).numpy(), [2, 2, 2, 2])

    def testExternalParameters(self):
        runtime = self.createRuntime(
            self.scale_model, parameter_providers={"encoded": self.parameters}
        )
        main = runtime.get_function_by_name("main")
        np.testing.assert_array_equal(main(INPUT).numpy(), [1, 2, 3, 4])

    def testLoadErrorsAreWrapped(self):
        missing = self.directory / "missing"
        for model, parameter_providers, cause in (
            (b"abcd", None, Exception),
            (str(self.double_model), None, TypeError),
            (missing, None, Exception),
            (self.scale_model, None, Exception),
            (self.scale_model, {"encoded": missing}, Exception),
        ):
            with self.subTest(model=model, parameter_providers=parameter_providers):
                with self.assertRaisesRegex(
                    ModelRuntimeError, "Failed to load model"
                ) as error:
                    self.createRuntime(model, parameter_providers=parameter_providers)
                self.assertIsInstance(error.exception.__cause__, cause)

    def testErrorsDoNotShareAnException(self):
        errors = []
        for _ in range(2):
            with self.assertRaises(ModelRuntimeError) as error:
                self.createRuntime(b"abcd")
            errors.append(error.exception)
        self.assertIsNot(errors[0], errors[1])


class CreateModelRuntimeTest(ModelTestCase):
    def testModule(self):
        runtime = create_model_runtime(self.double_model)
        self.assertIs(runtime.device, default_device("local-task"))
        result = runtime.get_function_by_name("main")(INPUT)
        np.testing.assert_array_equal(result.numpy(), [2, 2, 2, 2])

    def testCompileResult(self):
        config = CompileConfig(
            target_device=["local"],
            drivers=["local-sync"],
            runtime_flags=["--task_topology_group_count=1"],
        )
        result = CompileResult(
            vmfb=self.scale_model,
            compile_config=config,
            encoded_irpa=self.parameters,
            entry_function_name="main",
        )
        for model in (result, result.save(self.directory)):
            with self.subTest(type=type(model)):
                runtime = create_model_runtime(model)
                self.assertIs(runtime.driver, DriverList.CPU_SYNC)
                tensor = runtime.get_entry_function()(INPUT)
                np.testing.assert_array_equal(tensor.numpy(), [1, 2, 3, 4])

    def testSeveralDevices(self):
        drivers = (DriverList.CPU, DriverList.CPU_SYNC)
        for lead_allocator, driver in enumerate(drivers):
            with self.subTest(lead_allocator=lead_allocator):
                runtime = create_model_runtime(
                    self.double_model, drivers, device_lead_allocator=lead_allocator
                )
                self.assertEqual(
                    runtime.devices,
                    tuple(HalDeviceCache.get_default(driver) for driver in drivers),
                )
                self.assertIs(runtime.device, runtime.devices[lead_allocator])
                self.assertIs(runtime.driver, driver)
                main = runtime.get_function_by_name("main")
                result = main(from_any(INPUT, runtime.device))
                self.assertIs(result.device, runtime.device)
                np.testing.assert_array_equal(result.numpy(), [2, 2, 2, 2])

    def testResultOutlivesRuntime(self):
        for keep in (lambda result: result, rt.DeviceTensor.numpy):
            runtime = create_model_runtime(self.double_model)
            result = keep(runtime.get_function_by_name("main")(INPUT))
            del runtime
            HalDeviceCache.clear()
            gc.collect()
            np.testing.assert_array_equal(np.asarray(result), [2, 2, 2, 2])
            # Aborts if the device was deleted before its buffer.
            del result
            gc.collect()

    def testDoesNotImportTorch(self):
        code = """
            import sys
            class RejectTorch:
                def find_spec(name, path, target=None):
                    assert name != "torch"
            sys.meta_path.insert(0, RejectTorch)
            from pathlib import Path
            import numpy as np
            from iree.runtime.model_loading import create_model_runtime
            runtime = create_model_runtime(Path(sys.argv[1]))
            main = runtime.get_function_by_name("main")
            main(np.ones(4, dtype=np.float32)).numpy()
            """
        subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code), self.double_model], check=True
        )

    def testGetModelFunctionNames(self):
        # The parameters of the model are not needed for this.
        self.assertEqual(get_model_function_names(self.scale_model), ["main", "__init"])


if __name__ == "__main__":
    unittest.main()
