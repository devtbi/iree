# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from concurrent.futures import ThreadPoolExecutor
import threading
import time
import unittest
from unittest import mock

import numpy as np

import iree.runtime
from iree.runtime import system_setup
from iree.runtime.devices import (
    DLPackDevice,
    DLPackHalDeviceCache,
    HalDeviceCache,
    driver_from_hal_device,
)
from iree.runtime.drivers import (
    DLDeviceType,
    DriverData,
    DriverList,
    DriverRegistry,
)


class FakeDevice:
    """A device without hardware. An ordinal of None is not available."""

    def __init__(self, driver_name, ordinal):
        self.driver_name = driver_name
        self.ordinal = ordinal

    def query_i64(self, category, key):
        assert (category, key) == ("hal.device.dlpack", "device_ordinal")
        if self.ordinal is None:
            raise ValueError("NOT_FOUND")
        return self.ordinal


class FakeDriver:
    """A driver with the devices 3 and 7."""

    def __init__(self, name, default_ordinal=7):
        self.name = name
        self.default_ordinal = default_ordinal
        self.creation_time = 0
        self.created = []

    def create_default_device(self):
        self.created.append(self.name)
        return FakeDevice(self.name, self.default_ordinal)

    def create_device_by_uri(self, uri):
        self.created.append(uri)
        time.sleep(self.creation_time)
        ordinal = int(uri.removeprefix(f"{self.name}://"))
        if ordinal not in (3, 7):
            raise ValueError("NOT_FOUND")
        return FakeDevice(self.name, ordinal)


class DeviceTestCase(unittest.TestCase):
    """Starts each test with empty caches and restores the registry after it."""

    def setUp(self):
        for registry in (
            DriverRegistry._registry,
            DriverRegistry._dlpack_to_driver_map,
        ):
            patch = mock.patch.dict(registry)
            patch.start()
            self.addCleanup(patch.stop)
        for cache in (HalDeviceCache, DLPackHalDeviceCache):
            cache.clear()
            self.addCleanup(cache.clear)


class DLPackDeviceTest(unittest.TestCase):
    def testFromTuple(self):
        device = DLPackDevice.from_tuple((7, 1))
        self.assertIs(device.device_type, DLDeviceType.VULKAN)
        self.assertEqual(device.device_idx, 1)
        self.assertEqual(device.to_tuple(), (7, 1))
        self.assertEqual(repr(device), "DLPackDevice(device_type=VULKAN, device_idx=1)")

    def testDeviceTypeOutsideOfEnum(self):
        device = DLPackDevice(16, 0)
        self.assertEqual(device.to_tuple(), (16, 0))
        self.assertEqual(repr(device), "DLPackDevice(device_type=16, device_idx=0)")

    def testFromDLTensor(self):
        self.assertEqual(
            DLPackDevice.from_dltensor(np.zeros(1)), DLPackDevice(DLDeviceType.CPU, 0)
        )

    def testEquality(self):
        device = DLPackDevice(DLDeviceType.CUDA, 1)
        same = DLPackDevice(2, 1)
        self.assertEqual(device, same)
        self.assertTrue(device.is_same(same))
        self.assertEqual(hash(device), hash(same))
        for other in (
            DLPackDevice(DLDeviceType.CUDA, 0),
            DLPackDevice(DLDeviceType.ROCM, 1),
        ):
            self.assertNotEqual(device, other)
            self.assertFalse(device.is_same(other))
        # It is not just a tuple.
        self.assertNotEqual(device, (2, 1))

    def testFromHalDeviceWithoutOrdinal(self):
        for ordinal, error in ((None, "ordinal unavailable"), (-1, "Invalid.*-1")):
            with self.subTest(ordinal=ordinal):
                with self.assertRaisesRegex(ValueError, error):
                    DLPackDevice.from_hal_device(FakeDevice("vulkan", ordinal))

    def testFromHalDeviceOfUnknownDriver(self):
        device = FakeDevice("vulkan#0", 0)
        for function in (DLPackDevice.from_hal_device, driver_from_hal_device):
            with self.assertRaisesRegex(ValueError, "'vulkan#0' is not registered"):
                function(device)


class FakeDeviceTest(DeviceTestCase):
    def setUp(self):
        super().setUp()
        self.hal_drivers = {
            name: FakeDriver(name)
            for name in ("vulkan", "metal", "cuda", "amdgpu", "hip", "custom")
        }
        patch = mock.patch.object(
            system_setup, "get_driver", side_effect=self.hal_drivers.__getitem__
        )
        patch.start()
        self.addCleanup(patch.stop)

    def testDefaultAndOrdinalShareDevice(self):
        for name in ("vulkan", "metal", "cuda", "amdgpu", "hip"):
            driver = DriverRegistry.get_driver(name)
            for default_first in (True, False):
                with self.subTest(driver=name, default_first=default_first):
                    HalDeviceCache.clear()
                    if default_first:
                        default = HalDeviceCache.get_default(driver)
                        explicit = HalDeviceCache.get_or_create((name, 7))
                    else:
                        explicit = HalDeviceCache.get_or_create((name, 7))
                        default = HalDeviceCache.get_default(driver)
                    self.assertIs(default, explicit)
                    other = HalDeviceCache.get_or_create((name, 3))
                    self.assertIsNot(other, default)
                    self.assertIs(HalDeviceCache.get_or_create((name, 3)), other)
                    self.assertIs(HalDeviceCache.get_default(driver), default)

    def testCreatesDeviceByUri(self):
        HalDeviceCache.get_or_create(("cuda", 3))
        self.assertEqual(self.hal_drivers["cuda"].created, ["cuda://3"])

    def testDLPackCache(self):
        for device_type, name in (
            (DLDeviceType.CUDA, "cuda"),
            (DLDeviceType.VULKAN, "vulkan"),
            (DLDeviceType.METAL, "metal"),
            (DLDeviceType.ROCM, "amdgpu"),
        ):
            with self.subTest(driver=name):
                dlpack_device = DLPackDevice(int(device_type), 3)
                device = DLPackHalDeviceCache.get_or_create(dlpack_device)
                self.assertIs(device, HalDeviceCache.get_or_create((name, 3)))
                self.assertEqual(DLPackDevice.from_hal_device(device), dlpack_device)
        self.assertEqual(self.hal_drivers["hip"].created, [])

    def testDLPackCacheKeepsTheDriver(self):
        # A new tensor has to get the same HAL device as existing ones, also if a
        # plugin has registered its driver in the meantime.
        dlpack_device = DLPackDevice(DLDeviceType.VULKAN, 3)
        device = DLPackHalDeviceCache.get_or_create(dlpack_device)
        DriverRegistry.register_driver(
            DriverData(driver_id="custom", dlpack_type=DLDeviceType.VULKAN)
        )
        self.assertIs(DLPackHalDeviceCache.get_or_create(dlpack_device), device)
        DLPackHalDeviceCache.clear()
        self.assertEqual(
            DLPackHalDeviceCache.get_or_create(dlpack_device).driver_name, "custom"
        )

    def testDLPackCacheWithDeviceTypeOutsideOfEnum(self):
        dlpack_device = DLPackDevice(16, 3)
        with self.assertRaisesRegex(KeyError, "device type '16'"):
            DLPackHalDeviceCache.get_or_create(dlpack_device)
        DriverRegistry.register_driver(DriverData(driver_id="custom", dlpack_type=16))
        device = DLPackHalDeviceCache.get_or_create(dlpack_device)
        self.assertEqual(DLPackDevice.from_hal_device(device), dlpack_device)

    def testDefaultDeviceWithoutOrdinal(self):
        # For example a device that spans multiple GPUs.
        self.hal_drivers["amdgpu"].default_ordinal = None
        device = HalDeviceCache.get_default(DriverList.AMDGPU)
        self.assertIs(HalDeviceCache.get_default(DriverList.AMDGPU), device)
        with self.assertRaisesRegex(ValueError, "ordinal unavailable for amdgpu"):
            DLPackDevice.from_hal_device(device)
        self.assertIsNot(HalDeviceCache.get_or_create(("amdgpu", 3)), device)

    def testDriverWithoutDLPack(self):
        driver = DriverData(driver_id="custom", dlpack_type=DLDeviceType.NONE)
        DriverRegistry.register_driver(driver)
        device = HalDeviceCache.get_default(driver)
        self.assertIs(HalDeviceCache.get_default(driver), device)
        self.assertEqual(
            DLPackDevice.from_hal_device(device), DLPackDevice(DLDeviceType.NONE, 0)
        )
        # The 0 is not an ordinal.
        for ordinal in (0, 3):
            with self.subTest(ordinal=ordinal):
                with self.assertRaisesRegex(ValueError, "use its default device"):
                    HalDeviceCache.get_or_create(("custom", ordinal))
        self.assertEqual(self.hal_drivers["custom"].created, ["custom"])

    def testChecksCreatedDevice(self):
        for device, error in (
            (FakeDevice("cuda", 3), "selected family cuda"),
            (FakeDevice("vulkan", 7), "ordinal 3, backend selected ordinal 7"),
            (FakeDevice("vulkan", None), "ordinal unavailable"),
        ):
            with self.subTest(error=error):
                with mock.patch.object(
                    self.hal_drivers["vulkan"],
                    "create_device_by_uri",
                    return_value=device,
                ):
                    with self.assertRaisesRegex(ValueError, error):
                        HalDeviceCache.get_or_create(("vulkan", 3))
                # The rejected device is not in the cache.
                device = HalDeviceCache.get_or_create(("vulkan", 3))
                self.assertEqual(device.ordinal, 3)
                HalDeviceCache.clear()

    def testInvalidOrdinal(self):
        for ordinal in (-1, 1.5, 7.0, True, "3"):
            with self.subTest(ordinal=ordinal):
                with self.assertRaisesRegex(ValueError, "Invalid DLPack ordinal"):
                    HalDeviceCache.get_or_create(("vulkan", ordinal))
        self.assertEqual(self.hal_drivers["vulkan"].created, [])

    def testClear(self):
        default = HalDeviceCache.get_default(DriverList.VULKAN)
        other = HalDeviceCache.get_or_create(("vulkan", 3))
        HalDeviceCache.clear()
        self.assertIsNot(HalDeviceCache.get_or_create(("vulkan", 3)), other)
        self.assertIsNot(HalDeviceCache.get_default(DriverList.VULKAN), default)

    def testConcurrentUseCreatesOneDevice(self):
        self.hal_drivers["vulkan"].creation_time = 0.05
        num_threads = 8
        barrier = threading.Barrier(num_threads)

        def get(_):
            barrier.wait()
            return HalDeviceCache.get_or_create(("vulkan", 3))

        with ThreadPoolExecutor(num_threads) as executor:
            devices = list(executor.map(get, range(num_threads)))
        self.assertEqual(self.hal_drivers["vulkan"].created, ["vulkan://3"])
        for device in devices:
            self.assertIs(device, devices[0])


class DeviceTest(DeviceTestCase):
    def testCpuDevices(self):
        for driver in (DriverList.CPU, DriverList.CPU_SYNC):
            with self.subTest(driver=driver):
                device = HalDeviceCache.get_default(driver)
                self.assertEqual(driver_from_hal_device(device), driver)
                self.assertEqual(
                    DLPackDevice.from_hal_device(device),
                    DLPackDevice(DLDeviceType.CPU, 0),
                )
                self.assertIs(
                    HalDeviceCache.get_or_create((driver.get_id(), 0)), device
                )
                with self.assertRaisesRegex(ValueError, "must be zero, got 1"):
                    HalDeviceCache.get_or_create((driver.get_id(), 1))
        self.assertIs(
            DLPackHalDeviceCache.get_or_create(DLPackDevice(DLDeviceType.CPU, 0)),
            HalDeviceCache.get_default(DriverList.CPU),
        )

    def testVulkanDevice(self):
        try:
            device = HalDeviceCache.get_default(DriverList.VULKAN)
        except Exception as e:
            self.skipTest(f"Vulkan device unavailable: {e}")
        dlpack_device = DLPackDevice.from_hal_device(device)
        self.assertEqual(dlpack_device.device_type, DLDeviceType.VULKAN)
        self.assertIs(
            HalDeviceCache.get_or_create(("vulkan", dlpack_device.device_idx)), device
        )
        self.assertIs(DLPackHalDeviceCache.get_or_create(dlpack_device), device)
        with self.assertRaises(ValueError):
            HalDeviceCache.get_or_create(("vulkan", 1000))

    def testUnknownDriver(self):
        with self.assertRaisesRegex(KeyError, "'unknown' not found"):
            HalDeviceCache.get_or_create(("unknown", 0))

    def testIndependentOfTheCacheForUris(self):
        self.assertIsNot(
            HalDeviceCache.get_default(DriverList.CPU_SYNC),
            iree.runtime.get_device("local-sync"),
        )

    def testClearAllCaches(self):
        hal_driver = system_setup.get_driver("local-sync")
        device = HalDeviceCache.get_default(DriverList.CPU_SYNC)
        self.assertIs(system_setup.get_driver("local-sync"), hal_driver)
        HalDeviceCache.clear_all_caches()
        self.assertIsNot(system_setup.get_driver("local-sync"), hal_driver)
        self.assertIsNot(HalDeviceCache.get_default(DriverList.CPU_SYNC), device)


if __name__ == "__main__":
    unittest.main()
