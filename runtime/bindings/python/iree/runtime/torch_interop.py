# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""DeviceTensor and PyTorch interop.

PyTorch is optional. Nothing else in `iree.runtime` imports it, and this module is only
imported to convert from or to a PyTorch tensor.
"""

import logging

import torch  # pyright: ignore[reportMissingImports]
import torch.utils.dlpack  # pyright: ignore[reportMissingImports]

from ._binding import HalDevice, MemoryAccess, MemoryType
from .device_tensor import DeviceTensor
from .drivers import DLDeviceType, device_type_name
from .tensor_utils import _from_dlpack

__all__ = ["from_torch_trust_device", "to_torch"]

_LOGGER = logging.getLogger(__name__)


def from_torch_trust_device(
    tensor: torch.Tensor,
    device: HalDevice,
    memory_type: MemoryType | int,
    memory_access: MemoryAccess | int,
) -> DeviceTensor:
    """Imports a PyTorch tensor on a device that can access its memory."""
    if not tensor.is_contiguous():
        # The HAL only imports contiguous tensors.
        _LOGGER.warning("Copying tensor to be contiguous.")
        tensor = tensor.contiguous()
    # DLPack exports the stored values, without a pending conjugation or negation.
    tensor = tensor.resolve_conj().resolve_neg()
    return _from_dlpack(tensor, device, memory_type, memory_access)


def to_torch(tensor: DeviceTensor) -> torch.Tensor:
    """Exports a tensor to PyTorch, see `DeviceTensor.torch`."""
    _LOGGER.debug("Exporting to torch: %s", tensor.buffer_view)

    dlpack_device = tensor.dlpack_device
    if dlpack_device.device_type == DLDeviceType.NONE:
        return torch.from_numpy(tensor.numpy())

    def fallback_export(reason: str) -> torch.Tensor:
        _LOGGER.warning(
            "Zero-copy conversion of a tensor (with shape %s) failed because %s.",
            tensor.shape,
            reason,
        )
        return torch.from_numpy(tensor.numpy())

    # For the memory of other devices, the DLPack importer of PyTorch can return an
    # unusable tensor or crash the process instead of raising an error.
    if dlpack_device.device_type != DLDeviceType.CPU:
        return fallback_export(
            "torch DLPack import is unsupported for device type "
            f"{device_type_name(dlpack_device.device_type)}"
        )

    # These are the errors that the HAL bindings raise, see ApiStatusToPyExcClass() in
    # status_utils.cc.
    try:
        dlpack_capsule = tensor.device.create_dlpack_capsule(
            tensor.buffer_view, *dlpack_device.to_tuple()
        )
    except (IndexError, NotImplementedError, RuntimeError, ValueError):
        return fallback_export("device buffer could not be exported to DLPack capsule")
    try:
        return torch.utils.dlpack.from_dlpack(dlpack_capsule)
    except (IndexError, NotImplementedError, RuntimeError, ValueError):
        return fallback_export("DLPack could not be imported to PyTorch")
