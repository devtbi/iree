# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import ctypes
import gc
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import warnings

import iree.compiler
from iree.runtime import (
    HEAP_BUFFER_ALIGNMENT,
    DeviceTensor,
    MemoryAccess,
    MemoryType,
    save_archive_file,
    system_setup,
    tensor_utils,
)
from iree.runtime.devices import HalDeviceCache
from iree.runtime.drivers import (
    DLDeviceType,
    DriverData,
    DriverList,
    DriverRegistry,
)
from iree.runtime.model_loading import create_model_runtime
from iree.runtime.tensor_utils import from_any
from iree.runtime.torch_interop import from_torch_trust_device
import numpy as np
import torch
import torch.utils.dlpack

CPU_DRIVERS = (DriverList.CPU, DriverList.CPU_SYNC)

MODEL = """
util.global private @scale = #flow.parameter.named<"model"::"scale"> : tensor<4xf32>

func.func @double(%input: tensor<4xf32>) -> tensor<4xf32> {
  %result = arith.addf %input, %input : tensor<4xf32>
  return %result : tensor<4xf32>
}
func.func @echo_complex(%input: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  return %input : tensor<4xcomplex<f32>>
}
func.func @multiply(%lhs: tensor<?x2xf32>, %rhs: tensor<2x4xf32>) -> tensor<?x4xf32> {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %rows = tensor.dim %lhs, %c0 : tensor<?x2xf32>
  %empty = tensor.empty(%rows) : tensor<?x4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<?x4xf32>) -> tensor<?x4xf32>
  %result = linalg.matmul ins(%lhs, %rhs : tensor<?x2xf32>, tensor<2x4xf32>)
      outs(%init : tensor<?x4xf32>) -> tensor<?x4xf32>
  return %result : tensor<?x4xf32>
}
func.func @scale_by_parameter(%input: tensor<4xf32>) -> tensor<4xf32> {
  %scale = util.global.load @scale : tensor<4xf32>
  %result = arith.mulf %input, %scale : tensor<4xf32>
  return %result : tensor<4xf32>
}
func.func @transpose(%input: tensor<64x256xf32>) -> tensor<256x64xf32> {
  %empty = tensor.empty() : tensor<256x64xf32>
  %result = linalg.transpose ins(%input : tensor<64x256xf32>)
      outs(%empty : tensor<256x64xf32>) permutation = [1, 0]
  return %result : tensor<256x64xf32>
}
func.func @pad(%input: tensor<1x16x32x32xf32>) -> tensor<1x16x34x34xf32> {
  %zero = arith.constant 0.0 : f32
  %result = tensor.pad %input low[0, 0, 1, 1] high[0, 0, 1, 1] {
  ^bb0(%i: index, %j: index, %k: index, %l: index):
    tensor.yield %zero : f32
  } : tensor<1x16x32x32xf32> to tensor<1x16x34x34xf32>
  return %result : tensor<1x16x34x34xf32>
}
"""


def host_tensor(shape, dtype=torch.float32, misalignment=0):
    """Returns a tensor with an address that is `misalignment` past an aligned one."""
    size = int(np.prod(shape)) * dtype.itemsize
    storage = torch.zeros(size + 2 * HEAP_BUFFER_ALIGNMENT, dtype=torch.uint8)
    start = (misalignment - storage.data_ptr()) % HEAP_BUFFER_ALIGNMENT
    return storage[start : start + size].view(dtype).reshape(shape)


def create_cpu_device(driver=DriverList.CPU):
    """Returns a device that is not in the cache."""
    return system_setup.get_driver(driver.get_id()).create_default_device()


def set_dlpack_type(driver, dlpack_type):
    """Returns a context in which a driver has another DLPack device type."""
    driver_id = driver.get_id()
    data = DriverData(driver_id=driver_id, dlpack_type=dlpack_type)
    return mock.patch.dict(DriverRegistry._registry, {driver_id: data})


def get_vulkan_device():
    try:
        return HalDeviceCache.get_default(DriverList.VULKAN)
    except Exception as e:
        raise unittest.SkipTest(f"Vulkan device unavailable: {e}")


class TorchTestCase(unittest.TestCase):
    def setUp(self):
        self.device = HalDeviceCache.get_default(DriverList.CPU)

    def assertTensor(self, actual, expected):
        self.assertIsInstance(actual, torch.Tensor)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual, expected), f"{actual} != {expected}")

    def assertFallback(self, tensor, reason):
        """Exports a tensor through the host and returns the result."""
        with self.assertLogs("iree.runtime.torch_interop", "WARNING") as logs:
            exported = tensor.torch()
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], reason)
        return exported


class ImportTest(TorchTestCase):
    def importTensor(self, tensor):
        return from_torch_trust_device(
            tensor,
            self.device,
            memory_type=MemoryType.DEVICE_LOCAL,
            memory_access=MemoryAccess.READ | MemoryAccess.WRITE,
        )

    def testAlignedMemoryIsShared(self):
        for import_tensor in (
            self.importTensor,
            lambda tensor: from_any(tensor, self.device),
        ):
            tensor = host_tensor((4, 64))
            imported = import_tensor(tensor)
            self.assertEqual(imported.torch().data_ptr(), tensor.data_ptr())
            imported.numpy()[1, 2] = 17
            self.assertEqual(tensor[1, 2], 17)

    def testMisalignedMemoryIsCopied(self):
        # Compiled code relies on the alignment of its buffers.
        for dtype in (torch.float32, torch.bfloat16):
            for import_tensor in (
                self.importTensor,
                lambda tensor: from_any(tensor, self.device),
            ):
                with self.subTest(dtype=dtype):
                    tensor = host_tensor((4, 64), dtype, misalignment=16)
                    tensor.copy_(torch.arange(tensor.numel()).reshape(tensor.shape))
                    expected = tensor.clone()
                    imported = import_tensor(tensor)
                    tensor.zero_()
                    actual = imported.torch()
                    self.assertTensor(actual, expected)
                    self.assertEqual(actual.data_ptr() % HEAP_BUFFER_ALIGNMENT, 0)

    def testRoundTrip(self):
        for dtype in (
            torch.float64,
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.int16,
            torch.bool,
            torch.complex64,
        ):
            for shape in ((13, 3), (39,), ()):
                with self.subTest(dtype=dtype, shape=shape):
                    values = torch.arange(39)[: int(np.prod(shape))]
                    values = values.reshape(shape).to(dtype)
                    imported = self.importTensor(values)
                    self.assertTensor(imported.torch(), values)
                    self.assertTensor(imported.copy().torch(), values)
        empty = torch.empty((0, 3))
        self.assertTensor(from_any(empty, self.device).torch(), empty)

    def testLazyViewsAreResolved(self):
        for start in (0, 1):  # At least one of them is misaligned.
            storage = host_tensor(9, torch.complex64)
            storage.copy_(torch.arange(9) + 1j * torch.arange(1, 10))
            conjugated = storage[start : start + 8].conj()
            for view in (conjugated, conjugated[:1].imag):
                with self.subTest(start=start, conj=view.is_conj(), neg=view.is_neg()):
                    self.assertTrue(view.is_contiguous())
                    self.assertTrue(view.is_conj() or view.is_neg())
                    for imported in (
                        self.importTensor(view),
                        from_any(view, self.device),
                    ):
                        self.assertTensor(imported.torch(), view.clone())

    def testStridedTensorIsCopied(self):
        grid = torch.arange(24).reshape(4, 6)
        for tensor in (grid[:, ::2], grid.T, grid[:, 1:3], grid[:1].expand(4, 6)):
            with self.subTest(strides=tensor.stride()):
                with self.assertLogs("iree.runtime.torch_interop", "WARNING") as logs:
                    imported = from_any(tensor, self.device)
                self.assertRegex(logs.output[0], "Copying tensor to be contiguous")
                self.assertTensor(imported.torch(), tensor)

    def testPluginImportsSubclass(self):
        def import_parameter(tensor, device, memory_type, memory_access):
            return from_any(tensor.detach() + 1, device)

        hook = tensor_utils.get_plugin_manager().hook
        importers = {torch.nn.Parameter: import_parameter}
        with mock.patch.object(hook, "add_tensor_importer", return_value=[importers]):
            for tensor, expected in (
                (torch.nn.Parameter(torch.ones(4)), torch.full((4,), 2.0)),
                (torch.ones(4), torch.ones(4)),
            ):
                with self.subTest(type=type(tensor)):
                    imported = from_any(tensor, self.device)
                    self.assertTensor(imported.torch(), expected)

    def testRejectsSecondImporter(self):
        hook = tensor_utils.get_plugin_manager().hook
        importers = {torch.Tensor: from_torch_trust_device}
        with mock.patch.object(hook, "add_tensor_importer", return_value=[importers]):
            with self.assertRaisesRegex(ValueError, "importer <class 'torch.Tensor'>"):
                from_any(torch.ones(4), self.device)

    def testTensorThatRequiresGrad(self):
        parameter = torch.nn.Parameter(torch.ones(4))
        with self.assertRaisesRegex(BufferError, r"use tensor\.detach\(\)"):
            from_any(parameter, self.device)
        imported = from_any(parameter.detach(), self.device)
        self.assertTensor(imported.torch(), torch.ones(4))


class ExportTest(TorchTestCase):
    def testMemoryIsShared(self):
        for driver in CPU_DRIVERS:
            with self.subTest(driver=driver):
                device = HalDeviceCache.get_default(driver)
                array = np.arange(6, dtype=np.float32).reshape(2, 3)
                tensor = DeviceTensor.from_numpy(array, device)
                with self.assertNoLogs("iree.runtime.torch_interop", "WARNING"):
                    exported = tensor.torch()
                self.assertTensor(exported, torch.from_numpy(array))
                exported[1, 2] = 17
                self.assertEqual(tensor.numpy()[1, 2], 17)

    def testCapsuleHasTheDeviceOfTheStorage(self):
        class DLDevice(ctypes.Structure):
            _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]

        class DLTensorPrefix(ctypes.Structure):
            _fields_ = [("data", ctypes.c_void_p), ("device", DLDevice)]

        source = torch.tensor([2, 5, 9], dtype=torch.int32)
        original_import = torch.utils.dlpack.from_dlpack
        inspected = []

        def inspect_capsule(capsule):
            get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
            get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
            get_pointer.restype = ctypes.c_void_p
            pointer = get_pointer(capsule, b"dltensor")
            dl_tensor = ctypes.cast(pointer, ctypes.POINTER(DLTensorPrefix)).contents
            inspected.append((dl_tensor.device.device_type, dl_tensor.device.device_id))
            data = ctypes.cast(dl_tensor.data, ctypes.POINTER(ctypes.c_int32))
            np.testing.assert_array_equal(
                np.ctypeslib.as_array(data, shape=(3,)), source.numpy()
            )
            return original_import(capsule)

        tensor = from_any(source, self.device)
        with mock.patch.object(torch.utils.dlpack, "from_dlpack", inspect_capsule):
            exported = tensor.torch()
        self.assertEqual(inspected, [(DLDeviceType.CPU, 0)])
        self.assertTensor(exported, source)

    def testDriverWithoutDLPack(self):
        array = np.arange(3, dtype=np.int32)
        tensor = DeviceTensor.from_numpy(array, self.device)
        with set_dlpack_type(DriverList.CPU, DLDeviceType.NONE):
            with self.assertNoLogs("iree.runtime.torch_interop", "WARNING"):
                exported = tensor.torch()
        self.assertTensor(exported, torch.from_numpy(array))

    def testDeviceThatTorchCannotImport(self):
        array = np.arange(3, dtype=np.int32)
        tensor = DeviceTensor.from_numpy(array, self.device)
        # PyTorch can crash on the capsules of some devices, so there is no attempt.
        with set_dlpack_type(DriverList.CPU, DLDeviceType.VULKAN):
            with mock.patch.object(torch.utils.dlpack, "from_dlpack") as from_dlpack:
                exported = self.assertFallback(tensor, "device type VULKAN")
        from_dlpack.assert_not_called()
        self.assertTensor(exported, torch.from_numpy(array))

    def testVulkan(self):
        device = get_vulkan_device()
        for values in (
            torch.arange(24, dtype=torch.float32).reshape(4, 6),
            torch.arange(24, dtype=torch.int32)[::2],
            torch.tensor([1 + 2j, 3 + 4j]).conj().imag,
        ):
            with self.subTest(values=values):
                tensor = from_any(values, device, implicit_transfer=True)
                self.assertIs(tensor.device, device)
                exported = self.assertFallback(tensor, "device type VULKAN")
                self.assertTensor(exported, values)

    def testCapsuleCannotBeCreated(self):
        # DLPack has no flag for read-only memory before version 1.
        source = host_tensor(3)
        tensor = from_any(source, self.device, memory_access=MemoryAccess.READ)
        with warnings.catch_warnings():
            # PyTorch warns that it does not support read-only memory.
            warnings.simplefilter("ignore", UserWarning)
            exported = self.assertFallback(tensor, "could not be exported to DLPack")
        self.assertTensor(exported, source)

    def testCapsuleCannotBeImported(self):
        tensor = DeviceTensor.from_numpy(np.arange(3), self.device)
        with mock.patch.object(
            torch.utils.dlpack, "from_dlpack", side_effect=RuntimeError
        ):
            exported = self.assertFallback(tensor, "could not be imported to PyTorch")
        self.assertTensor(exported, torch.arange(3))

    def testTypeThatTorchLacks(self):
        array = np.arange(3, dtype=np.dtype("float8_e4m3fn"))
        tensor = DeviceTensor.from_numpy(array, self.device)
        with self.assertRaisesRegex(TypeError, "float8_e4m3fn"):
            tensor.torch()


class LifetimeTest(TorchTestCase):
    def testExportOutlivesTensorAndDevice(self):
        expected = torch.arange(1024, dtype=torch.float32)
        for driver in CPU_DRIVERS:
            for dlpack_type in (DLDeviceType.CPU, DLDeviceType.NONE):
                with self.subTest(driver=driver, dlpack_type=dlpack_type):
                    device = create_cpu_device(driver)
                    tensor = from_any(expected, device).copy()
                    with set_dlpack_type(driver, dlpack_type):
                        exported = tensor.torch()
                    del tensor, device
                    gc.collect()
                    self.assertTensor(exported, expected)
                    del exported
                    gc.collect()

    def testImportKeepsTheSource(self):
        source = host_tensor(1024)
        source.copy_(torch.arange(1024))
        tensor = from_any(source, self.device)
        del source
        gc.collect()
        self.assertTensor(tensor.torch(), torch.arange(1024, dtype=torch.float32))


class ModelTest(TorchTestCase):
    @classmethod
    def setUpClass(cls):
        temp_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp_dir.cleanup)
        # The model is mapped to memory until nothing refers to it.
        cls.addClassCleanup(gc.collect)
        cls.model = Path(temp_dir.name) / "model.vmfb"
        module = iree.compiler.compile_str(
            MODEL, target_backends=iree.compiler.core.DEFAULT_TESTING_BACKENDS
        )
        assert module is not None
        cls.model.write_bytes(module)
        cls.parameters = Path(temp_dir.name) / "parameters.irpa"
        save_archive_file({"scale": np.arange(4, dtype=np.float32)}, cls.parameters)

    def loadFunction(self, name, driver=DriverList.CPU):
        runtime = create_model_runtime(
            self.model, driver, parameter_providers={"model": self.parameters}
        )
        return runtime.get_function_by_name(name)

    def testCall(self):
        for driver in CPU_DRIVERS:
            with self.subTest(driver=driver):
                result = self.loadFunction("double", driver)(
                    torch.tensor([1.0, 2.0, 3.0, 4.0])
                )
                self.assertIsInstance(result, DeviceTensor)
                self.assertTensor(result.torch(), torch.tensor([2.0, 4.0, 6.0, 8.0]))

    def testCallWithDeviceTensor(self):
        function = self.loadFunction("double")
        result = function(function(from_any(torch.ones(4), self.device)))
        self.assertTensor(result.torch(), torch.full((4,), 4.0))

    def testCallWithDynamicShape(self):
        lhs, rhs = torch.randn(3, 2), torch.randn(2, 4)
        result = self.loadFunction("multiply")(lhs, rhs).torch()
        torch.testing.assert_close(result, lhs @ rhs)

    def testCallWithExternalParameters(self):
        result = self.loadFunction("scale_by_parameter")(torch.full((4,), 2.0))
        self.assertTensor(result.torch(), torch.tensor([0.0, 2.0, 4.0, 6.0]))

    def testCallWithViews(self):
        complex_values = torch.tensor([1 + 2j, 3 + 4j, 5 + 6j, 7 + 8j])
        function = self.loadFunction("double")
        for view in (
            complex_values.conj().imag,
            torch._neg_view(torch.arange(4.0)),
            torch.arange(8.0)[::2],
        ):
            with self.subTest(view=view):
                self.assertTensor(function(view).torch(), view + view)
        view = complex_values.conj()
        result = self.loadFunction("echo_complex")(view)
        self.assertTensor(result.torch(), view.resolve_conj())

    def testCallWithMisalignedTensor(self):
        # The compiler can use instructions that fault on a misaligned address.
        for name, shape, reference in (
            ("transpose", (64, 256), lambda tensor: tensor.T),
            (
                "pad",
                (1, 16, 32, 32),
                lambda tensor: torch.nn.functional.pad(tensor, (1, 1, 1, 1)),
            ),
        ):
            for driver in CPU_DRIVERS:
                with self.subTest(function=name, driver=driver):
                    values = host_tensor(shape, misalignment=16)
                    values.normal_()
                    result = self.loadFunction(name, driver)(values)
                    self.assertTensor(result.torch(), reference(values))

    def testResultOutlivesRuntime(self):
        result = self.loadFunction("double")(torch.ones(4)).torch()
        HalDeviceCache.clear()
        gc.collect()
        self.assertTensor(result, torch.full((4,), 2.0))
        # Aborts if the device was deleted before its buffer.
        del result
        gc.collect()


if __name__ == "__main__":
    unittest.main()
