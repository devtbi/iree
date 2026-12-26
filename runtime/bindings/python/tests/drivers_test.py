# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest
from unittest import mock

from iree.runtime import drivers
from iree.runtime.drivers import DLDeviceType, DriverInfo

# A device type of DLPack that DLDeviceType does not have.
OTHER_DEVICE_TYPE = 16


class DriversTest(unittest.TestCase):
    def setUp(self):
        for registry in (drivers._DRIVERS, drivers._DEFAULT_DRIVERS):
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
        for name, device_type in expected.items():
            with self.subTest(driver=name):
                self.assertEqual(
                    drivers.get_driver_info(name), DriverInfo(name, device_type)
                )

    def testDefaultDrivers(self):
        expected = {
            DLDeviceType.CPU: "local-task",
            DLDeviceType.CUDA: "cuda",
            DLDeviceType.VULKAN: "vulkan",
            DLDeviceType.METAL: "metal",
            DLDeviceType.ROCM: "amdgpu",
        }
        for device_type, name in expected.items():
            with self.subTest(device_type=device_type):
                driver = drivers.get_driver_info_for_device_type(device_type)
                self.assertEqual(driver.name, name)
                # Other libraries pass the type as a plain int.
                self.assertIs(
                    drivers.get_driver_info_for_device_type(int(device_type)), driver
                )

    def testUnknownDriver(self):
        # The name has to match exactly, repr(HalDevice) is not a driver name.
        for name in ("unknown", "local-task#0", "Vulkan", ""):
            with self.subTest(driver=name):
                with self.assertRaisesRegex(
                    ValueError, f"'{name}' is not registered.*local-task, local-sync"
                ):
                    drivers.get_driver_info(name)

    def testUnknownDeviceType(self):
        for device_type, name in (
            (DLDeviceType.NONE, "NONE"),
            (OTHER_DEVICE_TYPE, "16"),
        ):
            with self.subTest(device_type=name):
                with self.assertRaisesRegex(ValueError, f"device type {name}$"):
                    drivers.get_driver_info_for_device_type(device_type)

    def testRegisterDeviceTypeOutsideOfEnum(self):
        driver = DriverInfo("custom", OTHER_DEVICE_TYPE)
        drivers.register_driver_info(driver)
        self.assertIs(drivers.get_driver_info("custom"), driver)
        self.assertIs(
            drivers.get_driver_info_for_device_type(OTHER_DEVICE_TYPE), driver
        )
        with self.assertRaisesRegex(ValueError, "already registered.*device type 16"):
            drivers.register_driver_info(DriverInfo("custom", DLDeviceType.CPU))

    def testRegisterKeepsDefaultDriver(self):
        drivers.register_driver_info(DriverInfo("custom", DLDeviceType.VULKAN))
        self.assertEqual(
            drivers.get_driver_info_for_device_type(DLDeviceType.VULKAN).name, "vulkan"
        )

    def testRegisterDriverWithoutDLPack(self):
        drivers.register_driver_info(DriverInfo("custom", DLDeviceType.NONE))
        self.assertEqual(
            drivers.get_driver_info("custom").device_type, DLDeviceType.NONE
        )
        with self.assertRaisesRegex(ValueError, "device type NONE"):
            drivers.get_driver_info_for_device_type(DLDeviceType.NONE)

    def testRegisterAgain(self):
        drivers.register_driver_info(DriverInfo("vulkan", DLDeviceType.VULKAN))
        with self.assertRaisesRegex(
            ValueError, "'vulkan' is already registered.*device type VULKAN"
        ):
            drivers.register_driver_info(DriverInfo("vulkan", DLDeviceType.CPU))
        self.assertEqual(
            drivers.get_driver_info("vulkan").device_type, DLDeviceType.VULKAN
        )


if __name__ == "__main__":
    unittest.main()
