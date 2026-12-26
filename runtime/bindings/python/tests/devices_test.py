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
from iree.runtime import drivers, system_setup
from iree.runtime.devices import DLPackDevice, DeviceCache, device_cache
from iree.runtime.drivers import DLDeviceType, DriverInfo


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


class FakeDeviceTest(unittest.TestCase):
    def setUp(self):
        self.cache = DeviceCache()
        self.hal_drivers = {
            name: FakeDriver(name)
            for name in ("vulkan", "metal", "cuda", "amdgpu", "hip", "local-task")
        }
        self.hal_drivers["local-task"].default_ordinal = 0
        for patch in (
            mock.patch.object(
                system_setup, "get_driver", side_effect=self.hal_drivers.__getitem__
            ),
            mock.patch.dict(drivers._DRIVERS),
            mock.patch.dict(drivers._DEFAULT_DRIVERS),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def testDefaultAndOrdinalShareDevice(self):
        for name in ("vulkan", "metal", "cuda", "amdgpu", "hip"):
            for default_first in (True, False):
                with self.subTest(driver=name, default_first=default_first):
                    cache = DeviceCache()
                    ordinals = (None, 7) if default_first else (7, None)
                    first, second = (cache.get(name, ordinal) for ordinal in ordinals)
                    self.assertIs(first, second)
                    self.assertIs(cache.get(name), first)
                    other = cache.get(name, 3)
                    self.assertIsNot(other, first)
                    self.assertIs(cache.get(name, 3), other)

    def testCreatesDeviceByUri(self):
        self.cache.get("cuda", 3)
        self.assertEqual(self.hal_drivers["cuda"].created, ["cuda://3"])

    def testGetForDLPack(self):
        for device_type, name in (
            (DLDeviceType.CUDA, "cuda"),
            (DLDeviceType.VULKAN, "vulkan"),
            (DLDeviceType.METAL, "metal"),
            (DLDeviceType.ROCM, "amdgpu"),
        ):
            with self.subTest(driver=name):
                device = self.cache.get_for_dlpack(DLPackDevice(int(device_type), 3))
                self.assertIs(device, self.cache.get(name, 3))
                self.assertEqual(
                    DLPackDevice.from_hal_device(device), DLPackDevice(device_type, 3)
                )
        self.assertEqual(self.hal_drivers["hip"].created, [])

    def testGetForDLPackDeviceTypeOutsideOfEnum(self):
        with self.assertRaisesRegex(ValueError, "device type 16"):
            self.cache.get_for_dlpack(DLPackDevice(16, 3))
        drivers.register_driver_info(DriverInfo("custom", 16))
        self.hal_drivers["custom"] = FakeDriver("custom")
        device = self.cache.get_for_dlpack(DLPackDevice(16, 3))
        self.assertEqual(DLPackDevice.from_hal_device(device), DLPackDevice(16, 3))

    def testDefaultDeviceWithoutOrdinal(self):
        # For example a device that spans multiple GPUs.
        self.hal_drivers["amdgpu"].default_ordinal = None
        device = self.cache.get("amdgpu")
        self.assertIs(self.cache.get("amdgpu"), device)
        with self.assertRaisesRegex(ValueError, "'amdgpu' has no DLPack ordinal"):
            DLPackDevice.from_hal_device(device)
        self.assertIsNot(self.cache.get("amdgpu", 3), device)

    def testDriverWithoutDLPack(self):
        drivers.register_driver_info(DriverInfo("custom", DLDeviceType.NONE))
        self.hal_drivers["custom"] = FakeDriver("custom")
        device = self.cache.get("custom")
        self.assertIs(self.cache.get("custom"), device)
        self.assertEqual(
            DLPackDevice.from_hal_device(device), DLPackDevice(DLDeviceType.NONE, 0)
        )
        # The 0 is not an ordinal.
        for ordinal in (0, 3):
            with self.subTest(ordinal=ordinal):
                with self.assertRaisesRegex(ValueError, "only its default device"):
                    self.cache.get("custom", ordinal)
        self.assertEqual(self.hal_drivers["custom"].created, ["custom"])

    def testChecksCreatedDevice(self):
        for device, error in (
            (FakeDevice("cuda", 3), "driver name 'cuda'"),
            (FakeDevice("vulkan", 7), "no device 3, it selected device 7"),
            (FakeDevice("vulkan", None), "no DLPack ordinal"),
        ):
            with self.subTest(error=error):
                with mock.patch.object(
                    self.hal_drivers["vulkan"],
                    "create_device_by_uri",
                    return_value=device,
                ):
                    with self.assertRaisesRegex(ValueError, error):
                        self.cache.get("vulkan", 3)
                # The rejected device is not in the cache.
                self.assertEqual(self.cache.get("vulkan", 3).ordinal, 3)
                self.cache.clear()

    def testInvalidOrdinal(self):
        with self.assertRaisesRegex(ValueError, "Invalid device ordinal -1"):
            self.cache.get("vulkan", -1)
        for ordinal in (7.0, "7"):
            with self.subTest(ordinal=ordinal), self.assertRaises(TypeError):
                self.cache.get("vulkan", ordinal)
        self.assertEqual(self.hal_drivers["vulkan"].created, [])

    def testClear(self):
        default, other = self.cache.get("vulkan"), self.cache.get("vulkan", 3)
        self.cache.clear()
        self.assertIsNot(self.cache.get("vulkan", 3), other)
        self.assertIsNot(self.cache.get("vulkan", 7), default)
        self.assertIs(self.cache.get("vulkan"), self.cache.get("vulkan", 7))

    def testConcurrentGetCreatesOneDevice(self):
        self.hal_drivers["vulkan"].creation_time = 0.05
        num_threads = 8
        barrier = threading.Barrier(num_threads)

        def get(_):
            barrier.wait()
            return self.cache.get("vulkan", 3)

        with ThreadPoolExecutor(num_threads) as executor:
            devices = list(executor.map(get, range(num_threads)))
        self.assertEqual(self.hal_drivers["vulkan"].created, ["vulkan://3"])
        for device in devices:
            self.assertIs(device, devices[0])


class DeviceTest(unittest.TestCase):
    def testCpuDevices(self):
        cache = DeviceCache()
        for name in ("local-task", "local-sync"):
            with self.subTest(driver=name):
                device = cache.get(name)
                self.assertEqual(device.driver_name, name)
                self.assertEqual(
                    DLPackDevice.from_hal_device(device),
                    DLPackDevice(DLDeviceType.CPU, 0),
                )
                self.assertIs(cache.get(name, 0), device)
                with self.assertRaisesRegex(ValueError, "no device 1"):
                    cache.get(name, 1)
        self.assertIs(
            cache.get_for_dlpack(DLPackDevice(DLDeviceType.CPU, 0)),
            cache.get("local-task"),
        )

    def testVulkanDevice(self):
        cache = DeviceCache()
        try:
            device = cache.get("vulkan")
        except Exception as e:
            self.skipTest(f"Vulkan device unavailable: {e}")
        dlpack_device = DLPackDevice.from_hal_device(device)
        self.assertEqual(dlpack_device.device_type, DLDeviceType.VULKAN)
        self.assertIs(cache.get("vulkan", dlpack_device.device_idx), device)
        self.assertIs(cache.get_for_dlpack(dlpack_device), device)
        with self.assertRaises(ValueError):
            cache.get("vulkan", 1000)

    def testUnknownDriver(self):
        with self.assertRaisesRegex(ValueError, "'unknown' is not registered"):
            DeviceCache().get("unknown")

    def testSharedCache(self):
        self.assertIsInstance(device_cache, DeviceCache)
        self.assertIs(device_cache.get("local-sync"), device_cache.get("local-sync"))
        # Independent of the cache for URIs.
        self.assertIsNot(
            device_cache.get("local-sync"), iree.runtime.get_device("local-sync")
        )


if __name__ == "__main__":
    unittest.main()
