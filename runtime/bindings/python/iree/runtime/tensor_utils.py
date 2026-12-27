# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Import of the tensors of other libraries as `DeviceTensor`."""

from collections.abc import Callable
import logging
import sys
from typing import Any

from iree.core.plugins import merge_plugin_mappings
import numpy as np

from ._binding import (
    HEAP_BUFFER_ALIGNMENT,
    BufferUsage,
    HalDevice,
    MemoryAccess,
    MemoryType,
)
from .device_tensor import DeviceTensor
from .devices import (
    DLPackConvertible,
    DLPackDevice,
    DLPackHalDeviceCache,
    driver_from_hal_device,
)
from .drivers import DLDeviceType, device_type_name
from .plugins import get_plugin_manager

__all__ = ["TensorImporter", "from_any", "from_numpy"]

_LOGGER = logging.getLogger(__name__)

# Imports a tensor on a device that can access its memory.
TensorImporter = Callable[
    [Any, HalDevice, MemoryType | int, MemoryAccess | int], DeviceTensor
]


def from_numpy(
    array: np.ndarray,
    device: HalDevice,
    memory_type: MemoryType | int = MemoryType.DEVICE_LOCAL,
    allowed_usage: BufferUsage | int = BufferUsage.DEFAULT | BufferUsage.MAPPING,
) -> DeviceTensor:
    """Copies a NumPy array to a device, by default to memory that can be mapped."""
    return DeviceTensor.from_numpy(array, device, memory_type, allowed_usage)


def from_any(
    tensor: DLPackConvertible,
    device: HalDevice,
    implicit_transfer: bool = False,
    memory_type: MemoryType | int = MemoryType.DEVICE_LOCAL,
    memory_access: MemoryAccess | int = MemoryAccess.READ | MemoryAccess.WRITE,
) -> DeviceTensor:
    """Makes a tensor available on a device.

    CPU devices share host memory with the source if it is aligned to
    `HEAP_BUFFER_ALIGNMENT`, and use a copy otherwise.

    Args:
        tensor: The tensor. Tensors of other libraries must be in host memory.
        device: The device to use the tensor on.
        implicit_transfer: Copies the tensor if the device cannot access its
            memory. Otherwise, this is an error.
        memory_type: Memory type of the new buffer.
        memory_access: Access to memory that is shared with the source.

    Raises:
        BufferError: If the tensor cannot be exported with DLPack. This includes a
            tensor that is already on the device, if its driver cannot export it.
        ValueError: If the tensor cannot be imported, or if it needs a transfer
            that is not allowed.
    """
    source_device = _get_import_source_device(tensor, device)
    if source_device is None:
        return _from_any_trust_device(tensor, device, memory_type, memory_access)
    if not implicit_transfer:
        raise ValueError(
            "Tensor is not on device, and therefore needs to be transferred, "
            "but implicit transfer is not enabled"
        )
    if not isinstance(tensor, DeviceTensor):
        tensor = _from_any_trust_device(
            tensor, source_device, MemoryType.DEVICE_LOCAL, memory_access
        )
    _LOGGER.debug("Implicit copy of a tensor to the device %s", device)
    return tensor.copy_to(device, memory_type)


def _get_import_source_device(tensor: Any, device: HalDevice) -> HalDevice | None:
    """Returns the device to copy from, or None if `device` can use the memory."""
    # Compares types, because a device that spans multiple GPUs has no ordinal.
    device_type = driver_from_hal_device(device).get_dltype()
    if isinstance(tensor, DeviceTensor):
        if tensor.device is device:
            return None
        if tensor.driver.get_dltype() == device_type == DLDeviceType.CPU:
            return None
        return tensor.device

    if not isinstance(tensor, DLPackConvertible):
        raise ValueError(f"Cannot convert {type(tensor)} to DeviceTensor")
    source_device = DLPackDevice.from_dltensor(tensor)
    if source_device.device_type != DLDeviceType.CPU:
        # Whether devices can share memory depends on more than their DLPack type
        # and ordinal.
        raise ValueError(
            f"Cannot import foreign {device_type_name(source_device.device_type)} "
            "DLPack memory, copy the tensor to the CPU first"
        )
    if device_type == DLDeviceType.CPU:
        return None
    return DLPackHalDeviceCache.get_or_create(source_device)


def _from_any_trust_device(
    tensor: Any,
    device: HalDevice,
    memory_type: MemoryType | int,
    memory_access: MemoryAccess | int,
) -> DeviceTensor:
    """Imports a tensor on a device that can access its memory."""
    importers = merge_plugin_mappings(
        "tensor importer",
        # Those of plugins come first, their types may be subclasses of the others.
        [*get_plugin_manager().hook.add_tensor_importer(), _get_builtin_importers()],
    )
    for tensor_type, importer in importers.items():
        if isinstance(tensor, tensor_type):
            return importer(tensor, device, memory_type, memory_access)
    return _from_dlpack(tensor, device, memory_type, memory_access)


def _from_dlpack(
    tensor: DLPackConvertible,
    device: HalDevice,
    memory_type: MemoryType | int,
    memory_access: MemoryAccess | int,
) -> DeviceTensor:
    driver = driver_from_hal_device(device)
    if driver.get_dltype() == DLDeviceType.NONE:
        raise ValueError(
            f"Cannot import a DLPack tensor, driver '{driver}' has no DLPack support"
        )
    if driver.is_cpu():
        # As in the HAL, no access means all access. UNALIGNED makes the HAL
        # accept misaligned memory. It is copied below, which needs READ.
        memory_access = (
            (int(memory_access) or int(MemoryAccess.ALL))
            | MemoryAccess.READ
            | MemoryAccess.UNALIGNED
        )
    buffer_view = device.from_dlpack_capsule(
        tensor.__dlpack__(stream=None),
        memory_type=memory_type,
        memory_access=memory_access,
    )
    imported = DeviceTensor(buffer_view, device)
    return _copy_if_misaligned(imported, memory_type) if driver.is_cpu() else imported


def _copy_if_misaligned(
    tensor: DeviceTensor, memory_type: MemoryType | int
) -> DeviceTensor:
    """Returns a tensor with the alignment that compiled code relies on."""
    size = tensor.buffer_view.byte_length
    if size == 0:
        return tensor
    data = tensor.map().asarray([size], np.dtype(np.uint8))
    if data.ctypes.data % HEAP_BUFFER_ALIGNMENT == 0:
        return tensor
    _LOGGER.debug("Copying a tensor that is not aligned to %d", HEAP_BUFFER_ALIGNMENT)
    return tensor._copy_through_host(tensor.device, memory_type, BufferUsage.DEFAULT)


def _from_numpy_trust_device(
    array: np.ndarray,
    device: HalDevice,
    memory_type: MemoryType | int,
    memory_access: MemoryAccess | int,
) -> DeviceTensor:
    if not array.flags.contiguous:
        array = np.ascontiguousarray(array)
    return _from_dlpack(array, device, memory_type, memory_access)


def _from_torch_trust_device(
    tensor: Any,
    device: HalDevice,
    memory_type: MemoryType | int,
    memory_access: MemoryAccess | int,
) -> DeviceTensor:
    from .torch_interop import from_torch_trust_device

    return from_torch_trust_device(tensor, device, memory_type, memory_access)


def _get_builtin_importers() -> dict[type, TensorImporter]:
    """Returns importers for types that need more than their DLPack support."""
    importers: dict[type, TensorImporter] = {np.ndarray: _from_numpy_trust_device}
    # Not imported here, because its tensors only exist after somebody imported it. The
    # class is also missing while another thread imports PyTorch.
    torch_tensor = getattr(sys.modules.get("torch"), "Tensor", None)
    if torch_tensor is not None:
        importers[torch_tensor] = _from_torch_trust_device
    return importers
