# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Mapping between HAL devices and DLPack devices."""

import dataclasses
import operator
import threading

from . import system_setup
from ._binding import HalDevice
from .drivers import (
    DLDeviceType,
    DriverInfo,
    device_type_name,
    get_driver_info,
    get_driver_info_for_device_type,
)
from .typing import SupportsDLPack

__all__ = [
    "DLPackDevice",
    "DeviceCache",
    "device_cache",
]


@dataclasses.dataclass(frozen=True, repr=False)
class DLPackDevice:
    """A device as DLPack identifies it.

    Tensors on equal devices cannot always share memory, for example if they were
    created by different drivers.

    Args:
        device_type: A `DLDeviceType`, or an int for other types in `dlpack.h`.
        device_idx: Number of the device, as in the URI `vulkan://1`.
    """

    device_type: DLDeviceType | int
    device_idx: int

    def __post_init__(self):
        # Other libraries pass the type as an int.
        try:
            object.__setattr__(self, "device_type", DLDeviceType(self.device_type))
        except ValueError:
            pass

    @classmethod
    def from_tuple(cls, device: tuple[int, int]) -> "DLPackDevice":
        return cls(*device)

    @classmethod
    def from_dltensor(cls, tensor: SupportsDLPack) -> "DLPackDevice":
        """Returns the device of a tensor of any library that supports DLPack."""
        return cls.from_tuple(tensor.__dlpack_device__())

    @classmethod
    def from_hal_device(cls, device: HalDevice) -> "DLPackDevice":
        """Returns the DLPack device for a HAL device.

        For drivers without DLPack support, the type is `DLDeviceType.NONE`.

        Raises:
            ValueError: If the driver is not registered, or if the device has no
                ordinal, for example because it spans multiple GPUs.
        """
        driver = get_driver_info(device.driver_name)
        if driver.device_type == DLDeviceType.NONE:
            return cls(DLDeviceType.NONE, 0)
        try:
            ordinal = device.query_i64("hal.device.dlpack", "device_ordinal")
        except ValueError as e:
            raise ValueError(
                f"Device of driver '{driver.name}' has no DLPack ordinal. It spans "
                "multiple GPUs, or the driver does not report the ordinal"
            ) from e
        return cls(driver.device_type, ordinal)

    def to_tuple(self) -> tuple[int, int]:
        """Returns the tuple for `__dlpack_device__`."""
        return self.device_type, self.device_idx

    def is_same(self, other: "DLPackDevice") -> bool:
        return self == other

    def __repr__(self) -> str:
        return (
            f"DLPackDevice(device_type={device_type_name(self.device_type)}, "
            f"device_idx={self.device_idx})"
        )


class DeviceCache:
    """Cache with one HAL device per physical device.

    Buffers can only be used with the HAL device they were created for. The cache
    of `iree.runtime.get_device` is keyed by URI, so that `vulkan` and `vulkan://0`
    are two devices, even for the same GPU. This cache returns the same one for
    the default device of a driver and for its ordinal.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._devices: dict[tuple[str, int], HalDevice] = {}
        self._default_devices: dict[str, HalDevice] = {}

    def get(self, driver_name: str, ordinal: int | None = None) -> HalDevice:
        """Returns a device of a driver, by default its default device.

        Args:
            driver_name: Name of a registered driver, such as `vulkan`.
            ordinal: Number of the device, as in the URI `vulkan://1` and in
                DLPack.

        Raises:
            ValueError: If the driver or the device does not exist.
        """
        driver = get_driver_info(driver_name)
        with self._lock:
            if ordinal is None:
                return self._get_default(driver)
            return self._get_by_ordinal(driver, operator.index(ordinal))

    def get_for_dlpack(self, device: DLPackDevice) -> HalDevice:
        """Returns the device for a DLPack device.

        Raises:
            ValueError: If no driver has this device type, or if the device does
                not exist.
        """
        driver = get_driver_info_for_device_type(device.device_type)
        return self.get(driver.name, device.device_idx)

    def clear(self) -> None:
        """Removes all devices from the cache.

        Tensors keep their device alive. To use them with a device that the cache
        creates afterwards, they have to be copied to it.
        """
        with self._lock:
            self._devices.clear()
            self._default_devices.clear()

    def _get_default(self, driver: DriverInfo) -> HalDevice:
        device = self._default_devices.get(driver.name)
        if device is None:
            device = self._create(driver)
            if driver.device_type != DLDeviceType.NONE:
                try:
                    ordinal = DLPackDevice.from_hal_device(device).device_idx
                except ValueError:
                    pass  # Only available as the default device.
                else:
                    device = self._devices.setdefault((driver.name, ordinal), device)
            self._default_devices[driver.name] = device
        return device

    def _get_by_ordinal(self, driver: DriverInfo, ordinal: int) -> HalDevice:
        if driver.device_type == DLDeviceType.NONE:
            raise ValueError(
                f"Driver '{driver.name}' has no DLPack support, only its default "
                "device is available"
            )
        key = (driver.name, ordinal)
        device = self._devices.get(key)
        if device is None:
            if ordinal < 0:
                raise ValueError(f"Invalid device ordinal {ordinal}")
            if driver.device_type == DLDeviceType.CPU:
                # Its URIs have no ordinal.
                device = self._get_default(driver)
            else:
                device = self._create(driver, f"{driver.name}://{ordinal}")
            actual_ordinal = DLPackDevice.from_hal_device(device).device_idx
            if actual_ordinal != ordinal:
                raise ValueError(
                    f"Driver '{driver.name}' has no device {ordinal}, it selected "
                    f"device {actual_ordinal}"
                )
            self._devices[key] = device
        return device

    @staticmethod
    def _create(driver: DriverInfo, uri: str | None = None) -> HalDevice:
        hal_driver = system_setup.get_driver(driver.name)
        if uri is None:
            device = hal_driver.create_default_device()
        else:
            device = hal_driver.create_device_by_uri(uri)
        if device.driver_name != driver.name:
            raise ValueError(
                f"Driver '{driver.name}' created a device with the driver name "
                f"'{device.driver_name}'"
            )
        return device


device_cache = DeviceCache()
"""The cache that `iree.runtime` uses."""
