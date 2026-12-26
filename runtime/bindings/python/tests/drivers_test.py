# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest
from unittest import mock

from iree.runtime.drivers import (
    DLDeviceType,
    Driver,
    DriverData,
    DriverList,
    DriverRegistry,
)

# A device type of DLPack that DLDeviceType does not have.
OTHER_DEVICE_TYPE = 16


class DriverTest(unittest.TestCase):
    def testDriverData(self):
        driver = DriverData(driver_id="custom", dlpack_type=DLDeviceType.VULKAN)
        self.assertEqual(driver.get_id(), "custom")
        self.assertEqual(driver.get_dltype(), DLDeviceType.VULKAN)
        self.assertEqual(str(driver), "custom")

    def testIsCpu(self):
        self.assertTrue(DriverList.CPU.is_cpu())
        self.assertTrue(DriverList.CPU_SYNC.is_cpu())
        self.assertFalse(DriverList.VULKAN.is_cpu())

    def testOnlyIdentifiersAreCompared(self):
        class CustomDriver(Driver):
            def get_id(self):
                return "custom"

            def get_dltype(self):
                return DLDeviceType.CUDA

        driver = DriverData(driver_id="custom", dlpack_type=DLDeviceType.VULKAN)
        for same in (
            DriverData(driver_id="custom", dlpack_type=DLDeviceType.CPU),
            CustomDriver(),
        ):
            with self.subTest(driver=type(same)):
                self.assertEqual(driver, same)
                self.assertEqual(hash(driver), hash(same))
        self.assertNotEqual(driver, DriverList.VULKAN)
        self.assertNotEqual(driver, "custom")


class DriverRegistryTest(unittest.TestCase):
    def setUp(self):
        for registry in (
            DriverRegistry._registry,
            DriverRegistry._dlpack_to_driver_map,
        ):
            patch = mock.patch.dict(registry)
            patch.start()
            self.addCleanup(patch.stop)

    def testRegisteredDrivers(self):
        expected = {
            "local-task": DLDeviceType.CPU,
            "local-sync": DLDeviceType.CPU,
            "vulkan": DLDeviceType.VULKAN,
            "metal": DLDeviceType.METAL,
            "cuda": DLDeviceType.CUDA,
            "amdgpu": DLDeviceType.ROCM,
            "hip": DLDeviceType.ROCM,
        }
        actual = {d.get_id(): d.get_dltype() for d in DriverRegistry.get_drivers()}
        self.assertEqual(actual, expected)
        self.assertIs(DriverRegistry.get_driver("vulkan"), DriverList.VULKAN)

    def testDriversForDeviceTypes(self):
        for device_type, expected in (
            (DLDeviceType.CPU, DriverList.CPU),
            (DLDeviceType.CUDA, DriverList.CUDA),
            (DLDeviceType.VULKAN, DriverList.VULKAN),
            (DLDeviceType.METAL, DriverList.METAL),
            (DLDeviceType.ROCM, DriverList.AMDGPU),
        ):
            # Other libraries pass the type as a plain int.
            for key in (device_type, int(device_type)):
                with self.subTest(device_type=key):
                    self.assertIs(
                        DriverRegistry.get_any_driver_for_dltype(key), expected
                    )

    def testUnknownDriver(self):
        # The identifier has to match exactly, repr(HalDevice) is not one.
        for name in ("unknown", "local-task#0", "Vulkan", ""):
            with self.subTest(driver=name):
                with self.assertRaisesRegex(KeyError, f"'{name}' not found.*vulkan"):
                    DriverRegistry.get_driver(name)

    def testUnknownDeviceType(self):
        for device_type, name in (
            (DLDeviceType.NONE, "NONE"),
            (OTHER_DEVICE_TYPE, "16"),
        ):
            with self.subTest(device_type=name):
                with self.assertRaisesRegex(KeyError, f"device type '{name}'"):
                    DriverRegistry.get_any_driver_for_dltype(device_type)

    def testRegisterDriver(self):
        for device_type in (DLDeviceType.VULKAN, OTHER_DEVICE_TYPE):
            with self.subTest(device_type=device_type):
                driver = DriverData(driver_id="custom", dlpack_type=device_type)
                DriverRegistry.register_driver(driver)
                self.assertIs(DriverRegistry.get_driver("custom"), driver)
                self.assertIs(
                    DriverRegistry.get_any_driver_for_dltype(device_type), driver
                )
        self.assertIs(DriverRegistry.get_driver("vulkan"), DriverList.VULKAN)


if __name__ == "__main__":
    unittest.main()
