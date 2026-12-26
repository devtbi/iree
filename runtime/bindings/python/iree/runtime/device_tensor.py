# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tensors on HAL devices that are exchanged with other libraries."""

from collections.abc import Callable
import dataclasses
import logging
from typing import Any, cast

import numpy as np

from ._binding import (
    HEAP_BUFFER_ALIGNMENT,
    BufferUsage,
    HalBuffer,
    HalBufferView,
    HalDevice,
    HalElementType,
    MappedMemory,
    MemoryAccess,
    MemoryType,
)
from .array_interop import DeviceArray, asdevicearray
from .devices import device_cache, get_dlpack_device
from .drivers import DLDeviceType, DriverInfo, device_type_name, get_driver_info
from .typing import SupportsDLPack

__all__ = ["DeviceTensor"]

_LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, eq=False)
class DeviceTensor:
    """A tensor in the memory of a HAL device.

    It passes data between IREE and other libraries, through DLPack or NumPy and
    without a copy where possible. It has no array operations. `DeviceArray` has
    them, but no DLPack support.

    Args:
        buffer_view: Contents, shape and element type.
        device: The device that owns the buffer.
    """

    buffer_view: HalBufferView
    device: HalDevice

    @classmethod
    def from_any(
        cls,
        tensor: "DeviceTensor | np.ndarray | SupportsDLPack",
        device: HalDevice,
        implicit_transfer: bool = False,
        memory_type: MemoryType | int = MemoryType.DEVICE_LOCAL,
        memory_access: MemoryAccess | int = MemoryAccess.READ | MemoryAccess.WRITE,
    ) -> "DeviceTensor":
        """Makes a tensor available on a device.

        A tensor that is already on the device is returned as it is. CPU devices
        share host memory with the source if it is aligned to
        `HEAP_BUFFER_ALIGNMENT`, and use a copy otherwise.

        Args:
            tensor: The tensor. Except for `DeviceTensor`, it must be in host
                memory, and except for NumPy arrays, it must be contiguous.
            device: The device to use the tensor on.
            implicit_transfer: Copies the tensor if the device cannot access its
                memory. Otherwise, this is an error.
            memory_type: Memory type of the new buffer.
            memory_access: Access to memory that is shared with the source.

        Raises:
            TypeError: If the type of the tensor is not supported.
            ValueError: If the tensor cannot be imported from its device, or if
                it needs a transfer that is not allowed.
        """
        if isinstance(tensor, DeviceTensor):
            if tensor.device is device:
                return tensor
            source_type = _get_device_type(tensor.device)
        elif hasattr(tensor, "__dlpack_device__"):
            source_type, _ = tensor.__dlpack_device__()
            if source_type != DLDeviceType.CPU:
                # Whether devices can share memory depends on more than their
                # DLPack type and ordinal.
                raise ValueError(
                    "Cannot import a tensor from the DLPack device type "
                    f"{device_type_name(source_type)}, copy it to the CPU first"
                )
        else:
            raise TypeError(f"Cannot import {type(tensor)}, it does not support DLPack")

        if source_type == _get_device_type(device) == DLDeviceType.CPU:
            return _get_importer(tensor)(tensor, device, memory_type, memory_access)
        if not implicit_transfer:
            raise ValueError(
                f"Tensor is not on the device {device}. Copy it to the device or "
                "allow implicit transfers"
            )
        _LOGGER.debug("Copying a tensor to the device %s", device)
        if isinstance(tensor, np.ndarray):
            return cls.from_numpy(tensor, device, memory_type)
        if not isinstance(tensor, DeviceTensor):
            host_device = device_cache.get_for_dlpack(DLDeviceType.CPU, 0)
            tensor = _get_importer(tensor)(
                tensor, host_device, MemoryType.DEVICE_LOCAL, memory_access
            )
        return tensor.copy_to(device, memory_type)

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
    def driver(self) -> DriverInfo:
        """The driver of the device. Raises ValueError if it is not registered."""
        return get_driver_info(self.device.driver_name)

    @property
    def dlpack_device(self) -> tuple[int, int]:
        """The DLPack device type and ordinal of the device.

        The type is `DLDeviceType.NONE` if the driver has no DLPack support. Raises
        ValueError if the device has no ordinal, see
        `iree.runtime.devices.get_dlpack_device`.
        """
        return get_dlpack_device(self.device)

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
        tensor = self
        if not self.is_mappable():
            tensor = self._copy_on_device(
                MemoryType.HOST_LOCAL | MemoryType.DEVICE_VISIBLE,
                BufferUsage.MAPPING_SCOPED,
            )
        return tensor.buffer_view.map()

    def numpy(self) -> np.ndarray:
        """Returns the contents as a NumPy array.

        The array shares the memory of the tensor if the host can access it, and is
        a copy otherwise.
        """
        return self.to_host().asarray(self.shape, self.dtype)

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
            device_type, ordinal = self.dlpack_device
        except ValueError as e:
            raise BufferError(str(e)) from e
        if device_type == DLDeviceType.NONE:
            raise BufferError(f"Driver '{self.driver.name}' has no DLPack support")
        return device_type, ordinal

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
        return self._copy_from_host(
            self._map_bytes(), device, memory_type, allowed_usage
        )

    def _map_bytes(self) -> np.ndarray:
        """Like `numpy`, but returns the bytes, for any element type."""
        return self.to_host().asarray(
            [self.buffer_view.byte_length], np.dtype(np.uint8)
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

    def _copy_from_host(
        self,
        data: np.ndarray,
        device: HalDevice,
        memory_type: MemoryType | int,
        allowed_usage: BufferUsage | int = BufferUsage.DEFAULT,
    ) -> "DeviceTensor":
        """Copies `data` to a tensor with the shape and element type of this one."""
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


# Imports a host tensor on a CPU device. The arguments are the tensor, the device,
# the memory type and the memory access.
_Importer = Callable[
    [Any, HalDevice, MemoryType | int, MemoryAccess | int], DeviceTensor
]


def _get_device_type(device: HalDevice) -> int:
    return get_driver_info(device.driver_name).device_type


def _import_dlpack(
    tensor: SupportsDLPack,
    device: HalDevice,
    memory_type: MemoryType | int,
    memory_access: MemoryAccess | int,
) -> DeviceTensor:
    # As in the HAL, no access means all access. UNALIGNED makes the HAL accept
    # misaligned memory. Compiled code cannot, so it is copied, which needs READ.
    memory_access = int(memory_access) or int(MemoryAccess.ALL)
    imported = DeviceTensor(
        device.from_dlpack_capsule(
            tensor.__dlpack__(),
            memory_type=memory_type,
            memory_access=memory_access | MemoryAccess.READ | MemoryAccess.UNALIGNED,
        ),
        device,
    )
    data = imported._map_bytes()
    if data.size == 0 or data.ctypes.data % HEAP_BUFFER_ALIGNMENT == 0:
        return imported
    _LOGGER.debug("Copying a tensor that is not aligned to %d", HEAP_BUFFER_ALIGNMENT)
    return imported._copy_from_host(data, device, memory_type)


def _import_numpy(
    array: np.ndarray,
    device: HalDevice,
    memory_type: MemoryType | int,
    memory_access: MemoryAccess | int,
) -> DeviceTensor:
    try:
        return _import_dlpack(
            np.asarray(array, order="C"), device, memory_type, memory_access
        )
    except BufferError:
        # NumPy exports neither read-only arrays nor types such as bfloat16.
        return DeviceTensor.from_numpy(array, device, memory_type)


# Importers for types that need more than their DLPack support.
_IMPORTERS: dict[type, _Importer] = {
    np.ndarray: _import_numpy,
}


def _get_importer(tensor: Any) -> _Importer:
    for tensor_type, importer in _IMPORTERS.items():
        if isinstance(tensor, tensor_type):
            return importer
    return _import_dlpack
