# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import gc
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock
import weakref

import numpy as np

from iree.runtime import (
    HEAP_BUFFER_ALIGNMENT,
    BufferUsage,
    DeviceTensor,
    HalBufferView,
    HalElementType,
    MemoryAccess,
    MemoryType,
    VmInstance,
    VmVariantList,
    flags,
    system_setup,
)
from iree.runtime.devices import DLPackDevice, HalDeviceCache
from iree.runtime.drivers import (
    DLDeviceType,
    DriverData,
    DriverList,
    DriverRegistry,
)
from iree.runtime.tensor_utils import from_any, from_numpy

CPU_DRIVERS = (DriverList.CPU, DriverList.CPU_SYNC)
HOST_VISIBLE = MemoryType.HOST_LOCAL | MemoryType.DEVICE_VISIBLE
READ_WRITE = MemoryAccess.READ | MemoryAccess.WRITE


def host_array(values, dtype=np.float32, misalignment=0):
    """Returns an array with an address that is `misalignment` past an aligned one."""
    values = np.asarray(values, dtype=dtype)
    storage = np.zeros(values.nbytes + 2 * HEAP_BUFFER_ALIGNMENT, dtype=np.uint8)
    start = (misalignment - storage.ctypes.data) % HEAP_BUFFER_ALIGNMENT
    array = storage[start : start + values.nbytes].view(dtype).reshape(values.shape)
    array[...] = values
    return array


def create_cpu_device(driver=DriverList.CPU):
    """Returns a device that is not in the cache."""
    return system_setup.get_driver(driver.get_id()).create_default_device()


def disable_dlpack(driver):
    """Returns a context in which a driver has no DLPack support."""
    driver_id = driver.get_id()
    data = DriverData(driver_id=driver_id, dlpack_type=DLDeviceType.NONE)
    return mock.patch.dict(DriverRegistry._registry, {driver_id: data})


def get_devices():
    """Returns the CPU devices and a Vulkan device if there is one."""
    devices = [HalDeviceCache.get_default(driver) for driver in CPU_DRIVERS]
    try:
        devices.append(HalDeviceCache.get_default(DriverList.VULKAN))
    except Exception as e:
        print(f"Vulkan device unavailable: {e}")
    return devices


def make_arrays():
    grid = np.arange(24).reshape(4, 6)
    return {
        "float32": grid.astype(np.float32),
        "float16": grid.astype(np.float16),
        "bfloat16": grid.astype(np.dtype("bfloat16")),
        "int8": grid.astype(np.int8),
        "uint16": grid.astype(np.uint16),
        "float64": grid.astype(np.float64),
        "bool": grid % 2 == 0,
        "scalar": np.array(0.5, dtype=np.float32),
        "empty": np.empty((0, 3), dtype=np.float32),
        "strided": grid.astype(np.int32)[:, ::2],
        "transposed": grid.astype(np.int32).T,
    }


class DLPackTensor:
    """A tensor of a library that only supports DLPack."""

    def __init__(self, array, device=(DLDeviceType.CPU, 0)):
        self.array = array
        self.device = device

    def __dlpack_device__(self):
        return self.device

    def __dlpack__(self, *, stream=None):
        assert self.device[0] == DLDeviceType.CPU, "the capsule must not be created"
        return self.array.__dlpack__(stream=stream)


class OwnerArray(np.ndarray):
    """A NumPy array that can have attributes."""


def count_threads():
    return len(os.listdir("/proc/self/task")) if sys.platform == "linux" else 0


def queue_copy_with_last_reference(with_gil, target, semaphore):
    """Queues a copy whose source has the last references to the device.

    The copy waits for the value 1 of the semaphore and signals 2. After it, the
    worker deletes the source.
    """
    device = create_cpu_device()
    source = DeviceTensor.from_numpy(np.arange(3.0), device)
    # Python cannot queue a call for each of these, see Py_AddPendingCall().
    unused_capsules = [source.__dlpack__() for _ in range(100)]
    capsule = source.__dlpack__()
    if with_gil:
        # NumPy holds the GIL when it deletes the array with the capsule.
        array = host_array(np.arange(3.0), np.float64).view(OwnerArray)
        array.capsule = capsule
        capsule = array.__dlpack__()
    device.queue_copy(
        device.from_dlpack_capsule(capsule).get_buffer(),
        target.buffer_view.get_buffer(),
        wait_semaphores=[(semaphore, 1)],
        signal_semaphores=[(semaphore, 2)],
    )


def delete_device_on_its_worker(with_gil):
    flags.parse_flags("--task_topology_group_count=1")
    device = HalDeviceCache.get_default(DriverList.CPU)
    target = DeviceTensor.from_numpy(np.zeros(3), device)
    other_target = DeviceTensor.from_numpy(np.zeros(3), device)
    semaphore = device.create_semaphore(0)
    num_threads = count_threads()

    queue_copy_with_last_reference(with_gil, target, semaphore)
    gc.collect()
    semaphore.signal(1)
    semaphore.wait(2)
    np.testing.assert_array_equal(target.numpy(), np.arange(3.0))

    def fail(message):
        print(message, file=sys.stderr, flush=True)
        os._exit(1)  # Without cleanup, which could wait for the worker.

    # All devices of the driver share the worker.
    device.queue_copy(
        target.buffer_view.get_buffer(),
        other_target.buffer_view.get_buffer(),
        wait_semaphores=[(semaphore, 2)],
        signal_semaphores=[(semaphore, 3)],
    )
    if not semaphore.wait(3, timeout=5 * 10**9):
        fail("The worker is stuck")
    # Each device has a thread of its own.
    deadline = time.monotonic() + 5
    while count_threads() > num_threads:
        if time.monotonic() > deadline:
            fail("The device was not released")
        time.sleep(0.01)


class SignalAtExit:
    """Signals a semaphore when Python deletes its modules."""

    def __init__(self, semaphore):
        self.semaphore = semaphore

    def __del__(self):
        self.semaphore.signal(1)
        self.semaphore.wait(2)


def delete_device_on_its_worker_at_exit(with_gil):
    flags.parse_flags("--task_topology_group_count=1")
    device = HalDeviceCache.get_default(DriverList.CPU)
    target = DeviceTensor.from_numpy(np.zeros(3), device)
    semaphore = device.create_semaphore(0)
    queue_copy_with_last_reference(with_gil, target, semaphore)
    global signal_at_exit
    signal_at_exit = SignalAtExit(semaphore)


class DeviceTensorTest(unittest.TestCase):
    def setUp(self):
        self.device = HalDeviceCache.get_default(DriverList.CPU)

    def assertArray(self, actual, expected):
        self.assertIsInstance(actual, np.ndarray)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_array_equal(actual, expected)


class ImportTest(DeviceTensorTest):
    def testRoundTrip(self):
        for device in get_devices():
            for name, array in make_arrays().items():
                if name == "bfloat16":
                    continue  # NumPy cannot export it.
                with self.subTest(driver=device.driver_name, array=name):
                    tensor = from_any(array, device, implicit_transfer=True)
                    self.assertIs(tensor.device, device)
                    self.assertEqual(tensor.shape, array.shape)
                    self.assertEqual(tensor.dtype, array.dtype)
                    self.assertArray(tensor.numpy(), array)
                    self.assertArray(np.asarray(tensor), array)

    def testFromNumpyCopies(self):
        for device in get_devices():
            for name, array in make_arrays().items():
                with self.subTest(driver=device.driver_name, array=name):
                    tensor = DeviceTensor.from_numpy(array, device)
                    self.assertArray(tensor.numpy(), array)
                    self.assertFalse(np.shares_memory(tensor.numpy(), array))

    def testFromNumpyUnsupportedType(self):
        with self.assertRaisesRegex(ValueError, "datetime64"):
            DeviceTensor.from_numpy(np.zeros(2, dtype="datetime64[s]"), self.device)

    def testAlignedMemoryIsShared(self):
        for driver in CPU_DRIVERS:
            for wrap in (np.asarray, DLPackTensor):
                with self.subTest(driver=driver, wrap=wrap):
                    array = host_array([[1, 2], [3, 4]])
                    tensor = from_any(wrap(array), HalDeviceCache.get_default(driver))
                    self.assertTrue(np.shares_memory(tensor.numpy(), array))
                    tensor.numpy()[0, 0] = 17
                    self.assertEqual(array[0, 0], 17)

    def testMisalignedMemoryIsCopied(self):
        # Compiled code relies on the alignment of its buffers.
        for driver in CPU_DRIVERS:
            for wrap in (np.asarray, DLPackTensor):
                for values in ([[1, 2], [3, 4]], 5):
                    with self.subTest(driver=driver, wrap=wrap, values=values):
                        array = host_array(values, misalignment=16)
                        expected = array.copy()
                        tensor = from_any(
                            wrap(array), HalDeviceCache.get_default(driver)
                        )
                        array[...] = 0
                        actual = tensor.numpy()
                        self.assertArray(actual, expected)
                        self.assertEqual(actual.ctypes.data % HEAP_BUFFER_ALIGNMENT, 0)

    def testArrayWithoutDLPackSupport(self):
        read_only = host_array([1, 2, 3])
        read_only.flags.writeable = False
        for array in (read_only, np.zeros(3, dtype=np.dtype("bfloat16"))):
            with self.subTest(dtype=array.dtype):
                with self.assertRaises(BufferError):
                    from_any(array, self.device)
                self.assertArray(from_numpy(array, self.device).numpy(), array)

    def testFromNumpyCanBeMapped(self):
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                tensor = from_numpy(np.arange(3), device)
                usage = tensor.buffer_view.get_buffer().allowed_usage()
                self.assertTrue(usage & BufferUsage.MAPPING_SCOPED)

    def testMemoryAccess(self):
        for access, writeable in (
            (MemoryAccess.READ, False),
            (READ_WRITE, True),
            # As in the HAL, no access means all access.
            (MemoryAccess.NONE, True),
            # Reading always has to work.
            (MemoryAccess.WRITE, True),
        ):
            for misalignment in (0, 16):
                with self.subTest(access=access, misalignment=misalignment):
                    array = host_array([1, 2, 3], misalignment=misalignment)
                    actual = from_any(array, self.device, memory_access=access).numpy()
                    self.assertArray(actual, array)
                    # A copy belongs to the tensor and is always writeable.
                    self.assertEqual(
                        actual.flags.writeable, writeable or misalignment != 0
                    )

    def testTensorOnTheDevice(self):
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                tensor = from_numpy(np.arange(3), device, HOST_VISIBLE)
                if not tensor.driver.is_cpu():
                    # The driver cannot export its memory.
                    with self.assertRaisesRegex(BufferError, "Cannot export"):
                        from_any(tensor, device, implicit_transfer=True)
                    continue
                shared = from_any(tensor, device)
                self.assertIs(shared.device, device)
                self.assertArray(shared.numpy(), np.arange(3))
                self.assertTrue(np.shares_memory(shared.numpy(), tensor.numpy()))

    def testMemoryAccessOfTensorOnTheDevice(self):
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        shared = from_any(tensor, self.device, memory_access=MemoryAccess.READ)
        self.assertFalse(shared.numpy().flags.writeable)
        self.assertTrue(tensor.numpy().flags.writeable)

    def testCpuDevicesShareMemory(self):
        array = host_array([1, 2, 3])
        source = from_any(array, self.device)
        target_device = HalDeviceCache.get_default(DriverList.CPU_SYNC)
        tensor = from_any(source, target_device)
        self.assertIs(tensor.device, target_device)
        self.assertTrue(np.shares_memory(tensor.numpy(), array))

    def testImplicitTransfer(self):
        # Without DLPack support, the device does not count as a CPU device.
        with disable_dlpack(DriverList.CPU_SYNC):
            device = create_cpu_device(DriverList.CPU_SYNC)
            array = host_array([1, 2, 3])
            for source in (
                array,
                DLPackTensor(array),
                from_any(array, self.device),
            ):
                with self.subTest(source=type(source)):
                    with self.assertRaisesRegex(ValueError, "implicit transfer"):
                        from_any(source, device)
                    tensor = from_any(
                        source, device, implicit_transfer=True, memory_type=HOST_VISIBLE
                    )
                    self.assertIs(tensor.device, device)
                    self.assertArray(tensor.numpy(), array)
                    self.assertFalse(np.shares_memory(tensor.numpy(), array))
                    memory_type = tensor.buffer_view.get_buffer().memory_type()
                    self.assertEqual(memory_type & HOST_VISIBLE, HOST_VISIBLE)
            with self.assertRaisesRegex(BufferError, "no DLPack support"):
                tensor.__dlpack_device__()
            with self.assertRaisesRegex(BufferError, "no DLPack support"):
                tensor.__dlpack__()

    def testDeviceWithoutOrdinal(self):
        # Such as a default device that spans multiple GPUs.
        device = mock.Mock(wraps=self.device, driver_name="amdgpu")
        device.query_i64.side_effect = ValueError("NOT_FOUND")
        with mock.patch.object(DeviceTensor, "copy_to") as copy_to:
            from_any(np.arange(3), device, implicit_transfer=True)
        copy_to.assert_called_once_with(device, MemoryType.DEVICE_LOCAL)
        with self.assertRaisesRegex(BufferError, "ordinal unavailable"):
            DeviceTensor(mock.Mock(), device).__dlpack_device__()

    def testTorchIsNotImported(self):
        array = np.arange(3)
        # The empty module is what other threads see while one imports PyTorch.
        for module in (None, type(sys)("torch")):
            with self.subTest(module=module):
                with mock.patch.dict(sys.modules, {"torch": module}):
                    self.assertArray(from_any(array, self.device).numpy(), array)

    def testForeignDeviceIsRejected(self):
        for device_type, name in ((DLDeviceType.VULKAN, "VULKAN"), (16, "16")):
            with self.subTest(device_type=name):
                tensor = DLPackTensor(np.arange(3), (device_type, 0))
                with self.assertRaisesRegex(ValueError, f"foreign {name} DLPack"):
                    from_any(tensor, self.device, implicit_transfer=True)

    def testUnsupportedSource(self):
        for source in ([1, 2, 3], 5, None):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "Cannot convert"):
                    from_any(source, self.device)


class ExportTest(DeviceTensorTest):
    def testDriverAndDLPackDevice(self):
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                tensor = DeviceTensor.from_numpy(np.arange(3), device)
                self.assertEqual(tensor.driver.get_id(), device.driver_name)
                self.assertEqual(
                    tensor.dlpack_device, DLPackDevice.from_hal_device(device)
                )
                self.assertEqual(
                    tensor.dlpack_device.to_tuple(), tensor.__dlpack_device__()
                )
                self.assertEqual(
                    tensor.dlpack_device.device_type, tensor.driver.get_dltype()
                )

    def testDriverWithoutDLPack(self):
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        with disable_dlpack(DriverList.CPU):
            self.assertEqual(tensor.dlpack_device, DLPackDevice(DLDeviceType.NONE, 0))
            for export in (tensor.__dlpack_device__, tensor.__dlpack__):
                with self.assertRaisesRegex(BufferError, "no DLPack support"):
                    export()

    def testMap(self):
        usage = BufferUsage.DEFAULT | BufferUsage.MAPPING
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                tensor = DeviceTensor.from_numpy(
                    np.arange(3), device, HOST_VISIBLE, usage
                )
                self.assertTrue(tensor.is_mappable())
                mapped = tensor.map().asarray(tensor.shape, tensor.dtype)
                self.assertArray(mapped, np.arange(3))
                host = tensor.to_host().asarray(tensor.shape, tensor.dtype)
                self.assertTrue(np.shares_memory(host, mapped))

    def testMapUnmappableTensor(self):
        # The memory of CPU devices is always mappable.
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        with mock.patch.object(tensor, "is_mappable", return_value=False):
            with self.assertRaisesRegex(ValueError, "without a copy"):
                tensor.map()
            host = tensor.to_host().asarray(tensor.shape, tensor.dtype)
        self.assertArray(host, np.arange(3))
        self.assertFalse(np.shares_memory(host, tensor.numpy()))

    def testToHostWithoutNumpyType(self):
        # NumPy has no 4-bit integers, but their bytes are accessible.
        data = np.arange(12, dtype=np.uint8)
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                buffer = DeviceTensor.from_numpy(data, device).buffer_view.get_buffer()
                tensor = DeviceTensor(
                    HalBufferView(buffer, [4, 6], HalElementType.INT_4), device
                )
                with self.assertRaises(ValueError):
                    tensor.numpy()
                self.assertArray(tensor.to_host().asarray([12], data.dtype), data)

    def testArrayWithDtype(self):
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                tensor = DeviceTensor.from_numpy(np.arange(3, dtype=np.int32), device)
                expected = np.arange(3, dtype=np.float32)
                self.assertArray(np.asarray(tensor, dtype=np.float32), expected)
                self.assertArray(tensor.__array__(np.dtype(np.float32)), expected)

    def testArrayCopy(self):
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        shared = tensor.numpy()
        for copy, shares in ((None, True), (False, True), (True, False)):
            with self.subTest(copy=copy):
                array = tensor.__array__(copy=copy)
                self.assertEqual(np.shares_memory(array, shared), shares)
                self.assertArray(array, shared)

    def testArrayWithoutCopy(self):
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        with self.assertRaises(ValueError):
            np.asarray(tensor, dtype=np.float32, copy=False)
        with mock.patch.object(tensor, "is_mappable", return_value=False):
            with self.assertRaisesRegex(ValueError, "without a copy"):
                np.asarray(tensor, copy=False)

    def testUnmappableTensorIsStaged(self):
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        with mock.patch.object(tensor, "is_mappable", return_value=False):
            for copy in (None, True):
                with self.subTest(copy=copy):
                    actual = tensor.__array__(copy=copy)
                    self.assertArray(actual, np.arange(3))
        self.assertFalse(np.shares_memory(actual, tensor.numpy()))

    def testDLPack(self):
        for driver in CPU_DRIVERS:
            tensor = DeviceTensor.from_numpy(
                np.arange(6, dtype=np.float32).reshape(2, 3),
                HalDeviceCache.get_default(driver),
            )
            with self.subTest(driver=driver):
                self.assertEqual(tensor.__dlpack_device__(), (DLDeviceType.CPU, 0))
                actual = np.from_dlpack(tensor)
                self.assertArray(actual, tensor.numpy())
                self.assertTrue(np.shares_memory(actual, tensor.numpy()))

    def testDLPackArguments(self):
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        capsule = tensor.__dlpack__(
            stream=None, max_version=(1, 0), dl_device=(1, 0), copy=False
        )
        self.assertIn("dltensor", repr(capsule))
        with self.assertRaisesRegex(BufferError, "another device"):
            tensor.__dlpack__(dl_device=(DLDeviceType.CUDA, 0))

        copied = DeviceTensor(
            self.device.from_dlpack_capsule(tensor.__dlpack__(copy=True)), self.device
        )
        self.assertArray(copied.numpy(), tensor.numpy())
        self.assertFalse(np.shares_memory(copied.numpy(), tensor.numpy()))

    def testTorchIsNotInstalled(self):
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        with mock.patch.dict(sys.modules, {"torch": None}):
            sys.modules.pop("iree.runtime.torch_interop", None)
            with self.assertRaisesRegex(
                ImportError, r"iree-base-runtime\[torch\]"
            ) as error:
                tensor.torch()
            self.assertIsInstance(error.exception.__cause__, ModuleNotFoundError)

    def testDLPackUnsupportedElementType(self):
        tensor = DeviceTensor.from_numpy(
            np.arange(3, dtype=np.dtype("float8_e4m3fn")), self.device
        )
        with self.assertRaisesRegex(BufferError, "Cannot export"):
            tensor.__dlpack__()


class CopyTest(DeviceTensorTest):
    def testCopy(self):
        for device in get_devices():
            for name, array in make_arrays().items():
                with self.subTest(driver=device.driver_name, array=name):
                    source = DeviceTensor.from_numpy(array, device)
                    copy = source.copy()
                    self.assertIs(copy.device, device)
                    self.assertArray(copy.numpy(), array)
                    self.assertFalse(np.shares_memory(copy.numpy(), source.numpy()))

    def testCopyTo(self):
        devices = get_devices()
        for source_device in devices:
            for target_device in devices:
                for name, array in make_arrays().items():
                    with self.subTest(
                        source=source_device.driver_name,
                        target=target_device.driver_name,
                        array=name,
                    ):
                        source = DeviceTensor.from_numpy(array, source_device)
                        copy = source.copy_to(target_device)
                        self.assertIs(copy.device, target_device)
                        self.assertArray(copy.numpy(), array)
                        self.assertFalse(np.shares_memory(copy.numpy(), source.numpy()))

    def testCopyKeepsElementType(self):
        # NumPy has no type for the first one and maps the second to int32.
        target_device = HalDeviceCache.get_default(DriverList.CPU_SYNC)
        data = np.arange(12, dtype=np.uint8)
        for element_type, shape in (
            (HalElementType.INT_4, [4, 6]),
            (HalElementType.INT_32, [3]),
        ):
            buffer_view = self.device.allocator.allocate_buffer_copy(
                memory_type=MemoryType.DEVICE_LOCAL,
                allowed_usage=BufferUsage.DEFAULT,
                device=self.device,
                buffer=data,
                element_type=HalElementType.UINT_8,
            )
            tensor = DeviceTensor(
                HalBufferView(buffer_view.get_buffer(), shape, element_type),
                self.device,
            )
            for copy in (tensor.copy(), tensor.copy_to(target_device)):
                with self.subTest(element_type=element_type, device=copy.device):
                    self.assertEqual(copy.buffer_view.element_type, element_type)
                    self.assertEqual(copy.shape, tuple(shape))
                    self.assertArray(copy.to_host().asarray([12], data.dtype), data)
        with self.assertRaises(ValueError):
            DeviceTensor(
                HalBufferView(buffer_view.get_buffer(), [4, 6], HalElementType.INT_4),
                self.device,
            ).numpy()

    def testCopyOnDeviceDoesNotUseTheHost(self):
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                source = DeviceTensor.from_numpy(np.arange(3), device)
                with mock.patch.object(DeviceTensor, "to_host") as map_on_host:
                    copy = source.copy()
                map_on_host.assert_not_called()
                self.assertArray(copy.numpy(), np.arange(3))

    def testCopyWithoutTransferUsage(self):
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                source = DeviceTensor.from_numpy(
                    np.arange(3),
                    device,
                    memory_type=HOST_VISIBLE,
                    allowed_usage=BufferUsage.DISPATCH_STORAGE | BufferUsage.MAPPING,
                )
                self.assertArray(source.copy().numpy(), np.arange(3))

    def testCopyWithoutUsageUsesTheDefault(self):
        for device in get_devices():
            with self.subTest(driver=device.driver_name):
                source = DeviceTensor.from_numpy(np.arange(3), device)
                copy = source.copy(allowed_usage=BufferUsage.NONE)
                usage = copy.buffer_view.get_buffer().allowed_usage()
                self.assertEqual(usage & BufferUsage.DEFAULT, int(BufferUsage.DEFAULT))
                self.assertArray(copy.numpy(), np.arange(3))


class LifetimeTest(DeviceTensorTest):
    def testArrayOutlivesTensorAndDevice(self):
        expected = np.arange(1024, dtype=np.float32)
        for driver in CPU_DRIVERS:
            for source in (expected, host_array(expected), DLPackTensor(expected)):
                for export in (DeviceTensor.numpy, np.asarray, np.from_dlpack):
                    with self.subTest(driver=driver, export=export):
                        device = create_cpu_device(driver)
                        tensor = from_any(source, device).copy()
                        array = export(tensor)
                        del tensor, device
                        gc.collect()
                        self.assertArray(array, expected)
                        del array
                        gc.collect()

    def testBufferViewsKeepTheDevice(self):
        # Buffers use the allocator of their device when they are released.
        device = create_cpu_device()
        references = sys.getrefcount(device)
        tensor = from_any(host_array([1, 2, 3]), device)
        copy = tensor.copy()
        buffer_views = [tensor.buffer_view, copy.buffer_view]
        del tensor, copy
        gc.collect()
        self.assertGreaterEqual(sys.getrefcount(device), references + 2)
        del buffer_views
        gc.collect()
        self.assertEqual(sys.getrefcount(device), references)

    def testBufferViewsFromTheVmKeepTheDevice(self):
        # As for the results of calls, which come without their device.
        _instance = VmInstance()  # Registers the type of the buffer view.
        device = create_cpu_device()
        references = sys.getrefcount(device)
        results = VmVariantList(1)
        results.push_ref(from_any(host_array([1, 2, 3]), device).buffer_view)
        gc.collect()
        buffer_view = results.get_variant(0).deref(HalBufferView)
        del results
        self.assertEqual(sys.getrefcount(device), references)

        array = DeviceTensor(buffer_view, device).numpy()
        del buffer_view
        gc.collect()
        self.assertEqual(sys.getrefcount(device), references + 1)
        del device
        gc.collect()
        self.assertArray(array, np.array([1, 2, 3], dtype=np.float32))
        del array
        gc.collect()

    def testSharedMemoryIsReleasedOnAnotherThread(self):
        array = host_array([1, 2, 3])
        array_ref = weakref.ref(array)
        tensors = [from_any(array, self.device)]
        del array
        gc.collect()
        self.assertIsNotNone(array_ref())

        thread = threading.Thread(target=tensors.clear)
        thread.start()
        thread.join()
        gc.collect()
        self.assertIsNone(array_ref())

    def testDeviceIsDeletedOnItsWorker(self):
        # A hang can hold the GIL, so only another process can end it.
        test = Path(__file__)
        for call in (
            "delete_device_on_its_worker(with_gil=False)",
            "delete_device_on_its_worker(with_gil=True)",
            "delete_device_on_its_worker_at_exit(with_gil=False)",
        ):
            with self.subTest(call):
                subprocess.run(
                    [sys.executable, "-c", f"import {test.stem} as t; t.{call}"],
                    cwd=test.parent,
                    timeout=15,
                    check=True,
                )


if __name__ == "__main__":
    unittest.main()
