# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import gc
import unittest
from unittest import mock

import iree.compiler
import iree.runtime as rt
from iree.runtime.exceptions import ModelRuntimeError
from iree.runtime.model_function import ModelFunction
import numpy as np

_COMPILED_MODEL: bytes | None = None
_MODEL = """
func.func @double(%input: tensor<4xf32>) -> tensor<4xf32> {
  %result = arith.addf %input, %input : tensor<4xf32>
  return %result : tensor<4xf32>
}
func.func @echo_dynamic(%input: tensor<?x2xi32>) -> tensor<?x2xi32> {
  return %input : tensor<?x2xi32>
}
func.func @no_argument() -> tensor<2xi32> {
  %result = arith.constant dense<[1, 2]> : tensor<2xi32>
  return %result : tensor<2xi32>
}
func.func @no_result(%input: tensor<4xf32>) {
  return
}
func.func @add_and_subtract(
    %lhs: tensor<4xf32>, %rhs: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %sum = arith.addf %lhs, %rhs : tensor<4xf32>
  %difference = arith.subf %lhs, %rhs : tensor<4xf32>
  return %sum, %difference : tensor<4xf32>, tensor<4xf32>
}
func.func @first_element(%input: tensor<4xf32>) -> f32 {
  %index = arith.constant 0 : index
  %result = tensor.extract %input[%index] : tensor<4xf32>
  return %result : f32
}
"""

INPUT = np.array([1, 2, 3, 4], dtype=np.float32)


def compile_model() -> bytes:
    global _COMPILED_MODEL
    if _COMPILED_MODEL is None:
        _COMPILED_MODEL = iree.compiler.compile_str(
            _MODEL, target_backends=iree.compiler.core.DEFAULT_TESTING_BACKENDS
        )
    assert _COMPILED_MODEL is not None
    return _COMPILED_MODEL


def load_function(name: str) -> ModelFunction:
    config = rt.Config("local-task")
    vm_module = rt.VmModule.copy_buffer(config.vm_instance, compile_model())
    return ModelFunction(rt.load_vm_module(vm_module, config), name)


class ModelFunctionTest(unittest.TestCase):
    def testSignature(self):
        for name, arg_count, result_count in (
            ("double", 1, 1),
            ("no_argument", 0, 1),
            ("no_result", 1, 0),
            ("add_and_subtract", 2, 2),
        ):
            with self.subTest(function=name):
                function = load_function(name)
                self.assertEqual(function.function_name, name)
                self.assertEqual(function.arg_count, arg_count)
                self.assertEqual(function.result_count, result_count)

    def testCallWithNumpyArray(self):
        function = load_function("double")
        for call in (function, function.check_run):
            result = call(INPUT)
            self.assertIsInstance(result, rt.DeviceTensor)
            np.testing.assert_array_equal(result.numpy(), [2, 4, 6, 8])

    def testCallWithDeviceTensor(self):
        function = load_function("double")
        argument = rt.DeviceTensor.from_numpy(INPUT, function.vm_function._device)
        result = function(function(argument))
        np.testing.assert_array_equal(result.numpy(), [4, 8, 12, 16])

    def testCallWithMisalignedArray(self):
        storage = np.zeros(5, dtype=np.float32)
        for start in (0, 1):  # At least one of them is misaligned.
            array = storage[start : start + 4]
            array[:] = INPUT
            result = load_function("double")(array)
            np.testing.assert_array_equal(result.numpy(), [2, 4, 6, 8])

    def testCallWithEmptyArray(self):
        result = load_function("echo_dynamic")(np.zeros((0, 2), dtype=np.int32))
        self.assertEqual(result.shape, (0, 2))

    def testNumberOfResults(self):
        result = load_function("no_argument")()
        np.testing.assert_array_equal(result.numpy(), [1, 2])

        self.assertEqual(load_function("no_result")(INPUT), ())

        results = load_function("add_and_subtract")(INPUT, INPUT)
        self.assertIsInstance(results, tuple)
        for result, expected in zip(results, ([2, 4, 6, 8], [0] * 4), strict=True):
            self.assertIsInstance(result, rt.DeviceTensor)
            np.testing.assert_array_equal(result.numpy(), expected)

    def testResultOutlivesFunction(self):
        function = load_function("double")
        result = function(INPUT)
        del function
        gc.collect()
        np.testing.assert_array_equal(result.numpy(), [2, 4, 6, 8])

    def testResultIsNoTensor(self):
        with self.assertRaisesRegex(ValueError, "only tensor results .* got 1.0"):
            load_function("first_element")(INPUT)

    def testArgumentIsNoTensor(self):
        function = load_function("double")
        for argument in (1, 1.0, None, [1.0, 2.0, 3.0, 4.0], np.float32(1)):
            with self.subTest(argument=argument):
                with self.assertRaisesRegex(ValueError, "Cannot convert"):
                    function(argument)

    def testInvalidArguments(self):
        function = load_function("double")
        for args in ((), (INPUT, INPUT), (INPUT[:3],), (INPUT.astype(np.int32),)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    function(*args)

    def testKeywordArguments(self):
        with self.assertRaisesRegex(ValueError, "Keyword arguments"):
            load_function("double")(input=INPUT)

    def testCheckRunWrapsErrors(self):
        function = load_function("double")
        with self.assertRaisesRegex(ModelRuntimeError, "Failed to execute") as error:
            function.check_run(1)
        self.assertIsInstance(error.exception.__cause__, ValueError)

    def testUnknownFunction(self):
        with self.assertRaisesRegex(KeyError, "'unknown' not found"):
            load_function("unknown")

    def testDriverIsNotRegistered(self):
        with mock.patch.dict(rt.drivers.DriverRegistry._registry):
            load_function("double")  # Loads the plugins.
            del rt.drivers.DriverRegistry._registry["local-task"]
            with self.assertRaisesRegex(ValueError, "'local-task' is not registered"):
                load_function("double")


if __name__ == "__main__":
    unittest.main()
