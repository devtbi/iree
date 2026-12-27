# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Calls of the functions in a compiled model."""

import logging
from typing import Any

from ._binding import (
    _invoke_statics,
    ArgumentPacker,
    HalBufferView,
    InvokeContext,
    VmRef,
    VmVariantList,
)
from .device_tensor import DeviceTensor
from .devices import driver_from_hal_device
from .exceptions import catch_errors
from .function import FunctionInvoker
from .system_api import BoundModule
from .tensor_utils import from_any

__all__ = ["ModelFunction"]

_LOGGER = logging.getLogger(__name__)


class ModelFunction:
    """A function of a compiled model that takes and returns tensors.

    Args:
        vm_module: The loaded module of the model.
        function_name: Name of the function.

    Raises:
        KeyError: If the module has no such function.
        ValueError: If the driver of the device is not registered.
    """

    def __init__(self, vm_module: BoundModule, function_name: str):
        self.vm_function: FunctionInvoker = vm_module[function_name]
        self._function_name = function_name
        self._device = self.vm_function._device
        # Raises if the driver is not registered.
        driver_from_hal_device(self._device)

    def __call__(self, *args: Any, **kwds: Any) -> Any:
        """Calls the function and waits for the results.

        Args:
            args: A `DeviceTensor` is passed as it is and has to be usable on the
                device of the model. Tensors of other libraries are imported with
                `iree.runtime.tensor_utils.from_any`, which copies them if necessary.

        Returns:
            A `DeviceTensor`, or a tuple of them if the function does not have
            exactly one result.

        Raises:
            ValueError: If an argument cannot be imported or a result is not a tensor.
        """
        _LOGGER.debug("Executing function %s", self._function_name)

        if kwds:
            raise ValueError(
                "Keyword arguments to the runtime are currently not supported."
            )

        # Convert the python objects to HAL compatible types
        arg_list = self._import_to_vm(args)

        # VmVariantList collects function outputs. Initial size of 1 is arbitrary -
        # the list will automatically expand as needed during function execution.
        ret_list = VmVariantList(1)
        self.vm_function._invoke(arg_list, ret_list)

        # Convert back from HAL types to python types
        return self._export_from_vm(ret_list)

    @catch_errors("Failed to execute model")
    def check_run(self, *args: Any, **kwds: Any) -> Any:
        """Like a call, but raises every error as a `ModelRuntimeError`."""
        return self(*args, **kwds)

    @property
    def function_name(self) -> str:
        return self._function_name

    @property
    def arg_count(self) -> int:
        """The number of arguments the function expects."""
        return self.vm_function.vm_function.argument_count

    @property
    def result_count(self) -> int:
        """The number of results the function returns."""
        return self.vm_function.vm_function.result_count

    def _import_to_vm(self, flat_args: tuple[Any, ...]) -> VmVariantList:
        """Import arguments to VM format."""
        args = [self._import_tensor(x) for x in flat_args]
        invoke_context = InvokeContext(self._device)
        return ArgumentPacker(_invoke_statics, arg_descs=None).pack(
            invoke_context, args, {}
        )

    def _import_tensor(self, tensor: Any) -> HalBufferView:
        if isinstance(tensor, DeviceTensor):
            return tensor.buffer_view
        # Aligned host memory is imported zero-copy; other tensors are copied.
        imported_tensor = from_any(tensor, self._device, implicit_transfer=True)
        _LOGGER.debug("Imported from %s: %s", type(tensor), imported_tensor)
        return imported_tensor.buffer_view

    def _export_from_vm(self, ret_list: VmVariantList) -> Any:
        """Export return values from VM format."""
        results = []
        for ret_index in range(len(ret_list)):
            buffer_view = self._get_buffer_view(ret_list.get_variant(ret_index))
            results.append(DeviceTensor(buffer_view, self._device))
        if len(results) == 1:
            return results[0]
        return tuple(results)

    @staticmethod
    def _get_buffer_view(result: Any) -> HalBufferView:
        """Returns the buffer view that a function result refers to.

        Raises:
            ValueError: If the result is not a tensor.
        """
        buffer_view = (
            result.deref(HalBufferView, True) if isinstance(result, VmRef) else None
        )
        if not isinstance(buffer_view, HalBufferView):
            raise ValueError(f"only tensor results can be exported, got {result!r}")
        return buffer_view
