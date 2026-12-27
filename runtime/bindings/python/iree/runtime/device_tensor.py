# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tensors on HAL devices that are exchanged with other libraries."""

import dataclasses
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ._binding import (
    BufferUsage,
    HalBuffer,
    HalBufferView,
    HalDevice,
    HalElementType,
    MappedMemory,
    MemoryType,
)
from .array_interop import DeviceArray, asdevicearray
from .devices import DLPackDevice, driver_from_hal_device
from .drivers import DLDeviceType, Driver

if TYPE_CHECKING:
    # `torch` is a method in the class below.
    from torch import Tensor as TorchTensor  # pyright: ignore[reportMissingImports]

__all__ = ["DeviceTensor"]


@dataclasses.dataclass
class DeviceTensor:
    """A tensor in the memory of a HAL device.

    It passes data between IREE and other libraries, through DLPack or NumPy and
    without a copy where possible. `iree.runtime.tensor_utils.from_any` imports the
    tensors of other libraries. It has no array operations. `DeviceArray` has them,
    but no DLPack support.

    Args:
        buffer_view: Contents, shape and element type.
        device: The device that owns the buffer.
    """

    buffer_view: HalBufferView
    device: HalDevice

    def __post_init__(self) -> None:
        # Buffers use their device when they are released, but do not retain it.
        # Those that a call returns have no other link to it.
        self.buffer_view._keep_device_alive(self.device)

    @classmethod
    def from_numpy(
        cls,
        array: np.ndarray,
        device: HalDevice,
        memory_type: MemoryType | int = MemoryType.DEVICE_LOCAL,
        allowed_usage: BufferUsage | int = BufferUsage.DEFAULT,
    ) -> "DeviceTensor":
        """Copies a NumPy array to a device."""
        device_array = asdevicearray(
            device, array, memory_type=memory_type, allowed_usage=allowed_usage
        )
        return cls(device_array._buffer_view, device)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.buffer_view.shape)

    @property
    def dtype(self) -> np.dtype:
        """The NumPy data type. Raises ValueError if NumPy has no matching type."""
        return HalElementType.map_to_dtype(self.buffer_view.element_type)

    @property
    def driver(self) -> Driver:
        """The driver of the device. Raises ValueError if it is not registered."""
        return driver_from_hal_device(self.device)

    @property
    def dlpack_device(self) -> DLPackDevice:
        """The DLPack device, see `DLPackDevice.from_hal_device`."""
        return DLPackDevice.from_hal_device(self.device)

    def is_mappable(self) -> bool:
        """Returns whether the host can access the memory of the tensor."""
        return DeviceArray(self.device, self.buffer_view)._is_mappable()

    def map(self) -> MappedMemory:
        """Maps the memory of the tensor.

        Raises:
            ValueError: If the host cannot access the memory.
        """
        if not self.is_mappable():
            raise ValueError("The host cannot access the tensor without a copy")
        return self.buffer_view.map()

    def to_host(self) -> MappedMemory:
        """Maps the memory of the tensor, or of a copy if the host cannot access it.

        Unlike `numpy`, this also works for element types that NumPy lacks.
        """
        if self.is_mappable():
            return self.map()
        return self._copy_to_host().map()

    def numpy(self) -> np.ndarray:
        """Returns the contents as a NumPy array.

        The array shares the memory of the tensor if the host can access it, and is
        a copy otherwise.
        """
        return self.to_host().asarray(self.shape, self.dtype)

    def torch(self) -> "TorchTensor":
        """Returns the contents as a PyTorch tensor.

        The PyTorch tensor shares the memory of the tensor if `is_mappable()` returns
        True, as on CPU devices, and is a copy in host memory otherwise.

        Raises:
            ImportError: If PyTorch is not installed.
        """
        try:
            from .torch_interop import to_torch
        except ModuleNotFoundError as e:
            if e.name != "torch":
                raise
            raise ModuleNotFoundError(
                "PyTorch is not installed. The extra `iree-base-runtime[torch]` "
                "installs it",
                name="torch",
            ) from e
        return to_torch(self)

    def __array__(
        self, dtype: np.dtype | None = None, copy: bool | None = None
    ) -> np.ndarray:
        if not self.is_mappable():
            if copy is False:
                raise ValueError("The host cannot access the tensor without a copy")
            copy = None  # numpy() already makes one.
        return np.array(self.numpy(), dtype=dtype, copy=copy)

    def __dlpack_device__(self) -> tuple[int, int]:
        """Returns the DLPack device type and ordinal.

        Raises:
            BufferError: If the device cannot be identified with DLPack.
        """
        try:
            dlpack_device = self.dlpack_device
        except ValueError as e:
            raise BufferError(str(e)) from e
        if dlpack_device.device_type == DLDeviceType.NONE:
            raise BufferError(f"Driver '{self.driver}' has no DLPack support")
        return dlpack_device.to_tuple()

    def __dlpack__(
        self,
        *,
        stream: Any = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> Any:
        """Exports the tensor as a DLPack capsule.

        Args:
            stream: Ignored, because the contents are always ready.
            max_version: Ignored, the capsule is always unversioned.
            dl_device: The device to export to. Only the device of the tensor is
                supported.
            copy: Whether to export a copy.

        Raises:
            BufferError: If the tensor cannot be exported.
        """
        dlpack_device = self.__dlpack_device__()
        if dl_device is not None and tuple(dl_device) != dlpack_device:
            raise BufferError("Cannot export the tensor to another device")
        tensor = self.copy() if copy else self
        try:
            return self.device.create_dlpack_capsule(tensor.buffer_view, *dlpack_device)
        except (RuntimeError, ValueError) as e:
            raise BufferError("Cannot export the tensor with DLPack") from e

    def copy(
        self,
        memory_type: MemoryType | int = MemoryType.DEVICE_LOCAL,
        allowed_usage: BufferUsage | int = BufferUsage.DEFAULT,
    ) -> "DeviceTensor":
        """Copies the tensor on its device and waits for the copy."""
        return self.copy_to(self.device, memory_type, allowed_usage)

    def copy_to(
        self,
        device: HalDevice,
        memory_type: MemoryType | int = MemoryType.DEVICE_LOCAL,
        allowed_usage: BufferUsage | int = BufferUsage.DEFAULT,
    ) -> "DeviceTensor":
        """Copies the tensor to a device and waits for the copy."""
        usage = self.buffer_view.get_buffer().allowed_usage()
        if device is self.device and usage & BufferUsage.TRANSFER_SOURCE:
            return self._copy_on_device(memory_type, allowed_usage)
        # Devices cannot access each other's buffers in general.
        return self._copy_through_host(device, memory_type, allowed_usage)

    def _copy_to_host(self) -> "DeviceTensor":
        return self._copy_on_device(
            MemoryType.HOST_LOCAL | MemoryType.DEVICE_VISIBLE,
            BufferUsage.MAPPING_SCOPED,
        )

    def _copy_on_device(
        self, memory_type: MemoryType | int, allowed_usage: BufferUsage | int
    ) -> "DeviceTensor":
        source = self.buffer_view.get_buffer()
        target = self.device.allocator.allocate_buffer(
            memory_type=memory_type,
            # As in the HAL, no usage means the default usage.
            allowed_usage=(int(allowed_usage) or BufferUsage.DEFAULT)
            | BufferUsage.TRANSFER_TARGET,
            allocation_size=source.byte_length(),
        )
        semaphore = self.device.create_semaphore(0)
        self.device.queue_copy(
            source, target, wait_semaphores=[], signal_semaphores=[(semaphore, 1)]
        )
        semaphore.wait(1)
        return self._with_buffer(target, self.device)

    def _copy_through_host(
        self,
        device: HalDevice,
        memory_type: MemoryType | int,
        allowed_usage: BufferUsage | int,
    ) -> "DeviceTensor":
        # Copies bytes, because NumPy lacks some element types, such as INT_4.
        data = self.to_host().asarray(
            [self.buffer_view.byte_length], np.dtype(np.uint8)
        )
        buffer = device.allocator.allocate_buffer_copy(
            memory_type=memory_type,
            allowed_usage=allowed_usage,
            device=device,
            buffer=data,
        )
        return self._with_buffer(cast(HalBuffer, buffer), device)

    def _with_buffer(self, buffer: HalBuffer, device: HalDevice) -> "DeviceTensor":
        return DeviceTensor(
            HalBufferView(buffer, self.shape, self.buffer_view.element_type), device
        )
