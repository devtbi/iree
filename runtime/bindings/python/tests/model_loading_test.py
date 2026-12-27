# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests of the functions in model_loading that do not need a compiled model."""

import json
from pathlib import Path
import tempfile
import unittest

from iree.core.config import CompileConfig
from iree.core.result import CompileResult
from iree.runtime.drivers import DriverList
from iree.runtime.model_loading import (
    ModelRuntimeConfig,
    build_parameter_providers,
    create_model_runtime,
    create_model_runtime_from_cfg,
    normalize_driver_input,
    resolve_compile_output,
)

TWO_DRIVERS = (DriverList.CPU, DriverList.CPU_SYNC)


class NormalizeDriverInputTest(unittest.TestCase):
    def testDefault(self):
        self.assertEqual(normalize_driver_input(None, None), ((DriverList.CPU,), 0))

    def testOneDriver(self):
        for driver in (DriverList.VULKAN, (DriverList.VULKAN,), [DriverList.VULKAN]):
            for lead_allocator in (None, 0):
                with self.subTest(driver=driver, lead_allocator=lead_allocator):
                    self.assertEqual(
                        normalize_driver_input(driver, lead_allocator),
                        ((DriverList.VULKAN,), 0),
                    )

    def testSeveralDrivers(self):
        self.assertEqual(normalize_driver_input(TWO_DRIVERS, 1), (TWO_DRIVERS, 1))

    def testSeveralDriversNeedLeadAllocator(self):
        with self.assertRaisesRegex(ValueError, "must be specified when multiple"):
            normalize_driver_input(TWO_DRIVERS, None)

    def testLeadAllocatorOutOfRange(self):
        for driver, lead_allocator in (
            (DriverList.CPU, 1),
            (TWO_DRIVERS, 2),
            (TWO_DRIVERS, -1),
            ((), 0),
        ):
            with self.subTest(driver=driver, lead_allocator=lead_allocator):
                with self.assertRaisesRegex(ValueError, "is out of range"):
                    normalize_driver_input(driver, lead_allocator)

    def testLeadAllocatorIsNoInteger(self):
        for lead_allocator in ("0", True, 1.0):
            with self.subTest(lead_allocator=lead_allocator):
                with self.assertRaisesRegex(ValueError, "must be an integer"):
                    normalize_driver_input(TWO_DRIVERS, lead_allocator)


class ResolveCompileOutputTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.output_dir = Path(temp_dir.name).resolve()
        self.vmfb = self.output_dir / "model.vmfb"

    def saveResult(self, drivers=("local-task",), device_lead_allocator=0, **kwargs):
        """Saves a compile result and returns the path of its metadata.json."""
        config = CompileConfig(
            target_device=["local"],
            drivers=list(drivers),
            device_lead_allocator=device_lead_allocator,
            runtime_flags=["--task_topology_group_count=1"],
        )
        result = CompileResult(vmfb=self.vmfb, compile_config=config, **kwargs)
        return result.save(self.output_dir)

    def testModule(self):
        for output in (self.vmfb, str(self.vmfb)):
            with self.subTest(type=type(output)):
                self.assertEqual(
                    resolve_compile_output(output=output),
                    ModelRuntimeConfig(
                        model_vmfb=self.vmfb,
                        drivers=(DriverList.CPU,),
                        device_lead_allocator=0,
                        parameter_providers=None,
                    ),
                )

    def testModuleWithArguments(self):
        providers = {"model": self.output_dir / "parameters.irpa"}
        config = resolve_compile_output(
            output=self.vmfb,
            drivers=TWO_DRIVERS,
            device_lead_allocator=1,
            parameter_providers=providers,
            entry_function_name="main",
        )
        self.assertEqual(config.drivers, TWO_DRIVERS)
        self.assertEqual(config.device_lead_allocator, 1)
        self.assertEqual(config.parameter_providers, providers)
        self.assertEqual(config.entry_function_name, "main")

    def testMetadata(self):
        metadata = self.saveResult()
        for output in (metadata, str(metadata), CompileResult.load(metadata)):
            with self.subTest(type=type(output)):
                config = resolve_compile_output(output=output)
                self.assertEqual(config.model_vmfb, self.vmfb)
                self.assertEqual(config.drivers, (DriverList.CPU,))
                self.assertEqual(config.device_lead_allocator, 0)
                self.assertIsNone(config.parameter_providers)
                self.assertIsNone(config.entry_function_name)
                self.assertEqual(
                    config.runtime_flags, ["--task_topology_group_count=1"]
                )
                self.assertEqual(config.compile_result, CompileResult.load(metadata))

    def testDriversInMetadata(self):
        metadata = self.saveResult(("vulkan", "local-sync"), 1)
        config = resolve_compile_output(output=metadata)
        self.assertEqual(config.drivers, (DriverList.VULKAN, DriverList.CPU_SYNC))
        self.assertEqual(config.device_lead_allocator, 1)

    def testUnknownDriverInMetadata(self):
        with self.assertRaisesRegex(KeyError, "'unknown' not found in registry"):
            resolve_compile_output(output=self.saveResult(["unknown"]))

    def testEncodedParameters(self):
        encoded_irpa = self.output_dir / "output.irpa"
        config = resolve_compile_output(
            output=self.saveResult(encoded_irpa=encoded_irpa)
        )
        self.assertEqual(config.parameter_providers, {"encoded": encoded_irpa})

    def testArgumentsTakePrecedenceOverMetadata(self):
        metadata = self.saveResult(
            ("vulkan", "local-sync"),
            1,
            encoded_irpa=self.output_dir / "output.irpa",
            entry_function_name="recorded",
        )
        self.assertEqual(
            resolve_compile_output(output=metadata).entry_function_name, "recorded"
        )
        config = resolve_compile_output(
            output=metadata,
            drivers=TWO_DRIVERS,
            device_lead_allocator=0,
            parameter_providers={},
            entry_function_name="main",
        )
        self.assertEqual(config.drivers, TWO_DRIVERS)
        self.assertEqual(config.device_lead_allocator, 0)
        self.assertEqual(config.parameter_providers, {})
        self.assertEqual(config.entry_function_name, "main")

    def testInvalidMetadata(self):
        metadata = self.saveResult()
        metadata.write_text(json.dumps({"vmfb": "model.vmfb"}))
        with self.assertRaisesRegex(Exception, "compile_config"):
            resolve_compile_output(output=metadata)

    def testBuildParameterProviders(self):
        self.assertIsNone(build_parameter_providers())
        path = Path("output.irpa")
        self.assertEqual(build_parameter_providers(path), {"encoded": path})


class CreateModelRuntimeTest(unittest.TestCase):
    def testInvalidDevices(self):
        for drivers, lead_allocator, message in (
            ((), 0, "at least one driver is required; got 0"),
            (TWO_DRIVERS, -1, "device_lead_allocator is out of range"),
            ((DriverList.CPU,), 1, "device_lead_allocator is out of range"),
            ((DriverList.CPU,), "0", "device_lead_allocator must be an integer"),
            ((DriverList.CPU,), True, "device_lead_allocator must be an integer"),
        ):
            with self.subTest(drivers=drivers, lead_allocator=lead_allocator):
                config = ModelRuntimeConfig(
                    model_vmfb=Path("missing.vmfb"),
                    drivers=drivers,
                    device_lead_allocator=lead_allocator,
                    parameter_providers=None,
                )
                with self.assertRaisesRegex(ValueError, message):
                    create_model_runtime_from_cfg(config)

    def testSeveralDriversNeedLeadAllocator(self):
        with self.assertRaisesRegex(ValueError, "must be specified when multiple"):
            create_model_runtime("missing.vmfb", TWO_DRIVERS)


if __name__ == "__main__":
    unittest.main()
