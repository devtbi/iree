# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Mapping between HAL drivers and DLPack device types."""

import dataclasses
import enum
import threading

__all__ = [
    "DLDeviceType",
    "DriverInfo",
    "get_driver_info",
    "get_driver_info_for_device_type",
    "register_driver_info",
]


class DLDeviceType(enum.IntEnum):
    """DLPack device types of the drivers in IREE, from `dlpack.h`."""

    # Not in DLPack: the driver has no DLPack support.
    NONE = 0
    CPU = 1
    CUDA = 2
    VULKAN = 7
    METAL = 8
    ROCM = 10


def device_type_name(device_type: int) -> str:
    """Returns the name of a DLPack device type, or its number if it has none."""
    try:
        return DLDeviceType(device_type).name
    except ValueError:
        return str(device_type)


@dataclasses.dataclass(frozen=True)
class DriverInfo:
    """Properties of a HAL driver that the driver itself does not report.

    Args:
        name: Name of the driver, such as `local-task`.
        device_type: DLPack type of the devices of the driver, a `DLDeviceType`
            or another number from `dlpack.h`.
    """

    name: str
    device_type: int


_DRIVERS: dict[str, DriverInfo] = {}
_DEFAULT_DRIVERS: dict[int, DriverInfo] = {}
_REGISTRATION_LOCK = threading.Lock()


def register_driver_info(driver: DriverInfo) -> None:
    """Registers a driver, so that its devices can hold a `DeviceTensor`.

    The first driver with a device type stays the default for this type.

    Raises:
        ValueError: If the driver is registered with another device type.
    """
    with _REGISTRATION_LOCK:
        registered = _DRIVERS.setdefault(driver.name, driver)
        if registered != driver:
            raise ValueError(
                f"Driver '{driver.name}' is already registered with the DLPack "
                f"device type {device_type_name(registered.device_type)}"
            )
        if driver.device_type != DLDeviceType.NONE:
            _DEFAULT_DRIVERS.setdefault(driver.device_type, driver)


def get_driver_info(name: str) -> DriverInfo:
    """Returns the driver with a name, such as `HalDevice.driver_name`.

    Raises:
        ValueError: If the driver is not registered.
    """
    driver = _DRIVERS.get(name)
    if driver is None:
        raise ValueError(
            f"Driver '{name}' is not registered with register_driver_info(). "
            f"Registered drivers: {', '.join(_DRIVERS)}"
        )
    return driver


def get_driver_info_for_device_type(device_type: int) -> DriverInfo:
    """Returns the default driver for a DLPack device type.

    Raises:
        ValueError: If no driver has this device type.
    """
    driver = _DEFAULT_DRIVERS.get(device_type)
    if driver is None:
        raise ValueError(
            "No driver is registered for the DLPack device type "
            f"{device_type_name(device_type)}"
        )
    return driver


for _driver in (
    DriverInfo("local-task", DLDeviceType.CPU),
    DriverInfo("local-sync", DLDeviceType.CPU),
    DriverInfo("vulkan", DLDeviceType.VULKAN),
    DriverInfo("metal", DLDeviceType.METAL),
    DriverInfo("cuda", DLDeviceType.CUDA),
    # Before hip, because it is the newer driver for the same devices.
    DriverInfo("amdgpu", DLDeviceType.ROCM),
    DriverInfo("hip", DLDeviceType.ROCM),
):
    register_driver_info(_driver)
