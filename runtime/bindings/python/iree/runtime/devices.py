# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Mapping between HAL devices and DLPack devices, and caches for HAL devices."""

import threading
from typing import Any, Protocol, runtime_checkable

from . import _binding, system_setup
from ._binding import HalDevice
from .drivers import DLDeviceType, Driver, DriverRegistry, device_type_name

__all__ = [
    "DLPackConvertible",
    "DLPackDevice",
    "DLPackHalDeviceCache",
    "HalDeviceCache",
    "HalDeviceCacheKey",
    "device_ordinal",
    "driver_from_hal_device",
]


def driver_from_hal_device(device: HalDevice) -> Driver:
    """Returns the registered driver of a device.

    Raises:
        ValueError: If the driver is not registered.
    """
    try:
        return DriverRegistry.get_driver(device.driver_name)
    except KeyError as e:
        raise ValueError(
            f"The device driver family '{device.driver_name}' is not registered"
        ) from e


def device_ordinal(device: HalDevice, driver: Driver) -> int:
    """Returns the DLPack ordinal of a device, or 0 without DLPack support.

    Raises:
        ValueError: If the device has no ordinal, for example because it spans
            multiple GPUs.
    """
    if driver.get_dltype() == DLDeviceType.NONE:
        return 0
    try:
        ordinal = device.query_i64("hal.device.dlpack", "device_ordinal")
    except ValueError as e:
        raise ValueError(
            f"DLPack ordinal unavailable for {driver}. The device spans multiple "
            "GPUs, or the driver does not report the ordinal"
        ) from e
    if ordinal < 0 or (driver.is_cpu() and ordinal != 0):
        raise ValueError(f"Invalid DLPack ordinal for {driver}: {ordinal}")
    return ordinal


@runtime_checkable
class DLPackConvertible(Protocol):
    """An object that other libraries can import with DLPack."""

    def __dlpack__(
        self: Any,
        *,
        stream: Any | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[Any, int] | None = None,
        copy: bool | None = None,
    ) -> Any: ...

    def __dlpack_device__(self: Any) -> tuple[int, int]: ...


class DLPackDevice:
    """A device as DLPack identifies it.

    Tensors on equal devices cannot always share memory, for example if they were
    created by different drivers.

    Args:
        device_type: A `DLDeviceType`, or an int for other types in `dlpack.h`.
        device_idx: Ordinal of the device, as in the URI `vulkan://1`.
    """

    def __init__(self, device_type: DLDeviceType | int, device_idx: int):
        try:
            device_type = DLDeviceType(device_type)
        except ValueError:
            pass
        self._device_type = device_type
        self._device_idx = device_idx

    @classmethod
    def from_tuple(cls, device: tuple[int, int]) -> "DLPackDevice":
        return cls(device[0], device[1])

    @classmethod
    def from_dltensor(cls, tensor: DLPackConvertible) -> "DLPackDevice":
        return cls.from_tuple(tensor.__dlpack_device__())

    @classmethod
    def from_hal_device(cls, device: HalDevice) -> "DLPackDevice":
        """Returns the DLPack device for a HAL device.

        The type is `DLDeviceType.NONE` if the driver has no DLPack support.

        Raises:
            ValueError: If the driver is not registered or the device has no
                ordinal, see `device_ordinal`.
        """
        driver = driver_from_hal_device(device)
        return cls(driver.get_dltype(), device_ordinal(device, driver))

    @property
    def device_type(self) -> DLDeviceType | int:
        return self._device_type

    @property
    def device_idx(self) -> int:
        return self._device_idx

    def to_tuple(self) -> tuple[int, int]:
        """Returns the tuple for `__dlpack_device__`."""
        return int(self._device_type), self._device_idx

    def is_same(self, other: "DLPackDevice") -> bool:
        """Returns whether the type and the ordinal match."""
        return (
            self._device_type == other.device_type
            and self._device_idx == other.device_idx
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DLPackDevice):
            return NotImplemented
        return self.is_same(other)

    def __hash__(self) -> int:
        return hash((self._device_type, self._device_idx))

    def __repr__(self) -> str:
        return (
            f"DLPackDevice(device_type={device_type_name(self._device_type)}, "
            f"device_idx={self._device_idx})"
        )


# The driver identifier and the ordinal of the device.
HalDeviceCacheKey = tuple[str, int]


class _HalDeviceCacheImpl:
    def __init__(self):
        self._default_device_cache: dict[str, HalDevice] = {}
        self._device_cache: dict[HalDeviceCacheKey, HalDevice] = {}

    def get_or_create(self, key: HalDeviceCacheKey) -> HalDevice:
        if type(key[1]) is not int or key[1] < 0:
            raise ValueError(f"Invalid DLPack ordinal: {key[1]}")
        if key in self._device_cache:
            return self._device_cache[key]
        return self._create_and_cache(key)

    def get_default(self, driver: Driver) -> HalDevice:
        if driver.get_id() in self._default_device_cache:
            return self._default_device_cache[driver.get_id()]
        return self._default_and_cache(driver.get_id())

    def _create_and_cache(self, key: HalDeviceCacheKey) -> HalDevice:
        driver_id, ordinal = key
        driver = DriverRegistry.get_driver(driver_id)
        if driver.is_cpu() and ordinal != 0:
            raise ValueError(f"CPU device ordinal must be zero, got {ordinal}")
        if driver.get_dltype() == DLDeviceType.NONE:
            raise ValueError(
                f"{driver_id} has no DLPack ordinal; use its default device"
            )
        hal_driver = system_setup.get_driver(driver_id)
        if driver.is_cpu():
            device = hal_driver.create_default_device()
        else:
            device = hal_driver.create_device_by_uri(f"{driver_id}://{ordinal}")
        self._verify_family(device, driver_id)
        actual_ordinal = device_ordinal(device, driver)
        if actual_ordinal != ordinal:
            raise ValueError(
                f"Requested {driver_id} ordinal {ordinal}, backend selected ordinal "
                f"{actual_ordinal}"
            )
        self._device_cache[key] = device
        return device

    @staticmethod
    def _verify_family(device: HalDevice, driver_id: str) -> None:
        actual_driver = driver_from_hal_device(device)
        if actual_driver.get_id() != driver_id:
            raise ValueError(
                f"Requested driver family {driver_id}, backend selected family "
                f"{actual_driver}"
            )

    def _default_and_cache(self, driver_id: str) -> HalDevice:
        driver = DriverRegistry.get_driver(driver_id)
        device = system_setup.get_driver(driver_id).create_default_device()
        self._verify_family(device, driver_id)
        if driver.get_dltype() != DLDeviceType.NONE:
            try:
                ordinal = device_ordinal(device, driver)
            except ValueError:
                pass  # The default device of `amdgpu` spans all GPUs.
            else:
                device = self._device_cache.setdefault((driver_id, ordinal), device)
        self._default_device_cache[driver_id] = device
        return device

    def clear(self) -> None:
        self._device_cache.clear()
        self._default_device_cache.clear()


class HalDeviceCache:
    """Cache with one HAL device per driver and DLPack ordinal.

    Buffers can only be used with the HAL device they were created for. The cache
    of `iree.runtime.get_device` is keyed by URI, so that `vulkan` and `vulkan://0`
    are two devices, even for the same GPU.
    """

    _lock = threading.RLock()
    _impl = _HalDeviceCacheImpl()

    @classmethod
    def get_or_create(cls, key: HalDeviceCacheKey) -> HalDevice:
        """Returns the device with an ordinal.

        Raises:
            KeyError: If the driver is not registered.
            ValueError: If the device does not exist.
        """
        with cls._lock:
            return cls._impl.get_or_create(key)

    @classmethod
    def get_default(cls, driver: Driver) -> HalDevice:
        """Returns the default device of a driver.

        Raises:
            KeyError: If the driver is not registered.
        """
        with cls._lock:
            return cls._impl.get_default(driver)

    @classmethod
    def clear(cls) -> None:
        """Clears the cache. Tensors keep their device alive."""
        with cls._lock:
            cls._impl.clear()

    @classmethod
    def clear_hal_driver_cache(cls) -> None:
        """Clears the cache of HAL drivers, so that they read their flags again."""
        with cls._lock:
            _binding.clear_hal_driver_cache()

    @classmethod
    def clear_all_caches(cls) -> None:
        """Clears the caches of HAL devices and HAL drivers."""
        cls.clear()
        cls.clear_hal_driver_cache()


class _DLPackHalDeviceCacheImpl:
    def __init__(self):
        self._key_cache: dict[DLPackDevice, HalDeviceCacheKey] = {}

    def get_or_create(self, dlpack_device: DLPackDevice) -> HalDevice:
        key = self._key_cache.get(dlpack_device)
        if key is None:
            key = self._create_and_cache(dlpack_device)
        return HalDeviceCache.get_or_create(key)

    def _create_and_cache(self, dlpack_device: DLPackDevice) -> HalDeviceCacheKey:
        driver = DriverRegistry.get_any_driver_for_dltype(dlpack_device.device_type)
        key = (driver.get_id(), dlpack_device.device_idx)
        self._key_cache[dlpack_device] = key
        return key

    def clear(self) -> None:
        self._key_cache.clear()


class DLPackHalDeviceCache:
    """Cache with one HAL device per DLPack device.

    A DLPack device keeps the driver of its first use, also if another one is
    registered for its type later. Otherwise, new tensors would get another HAL
    device than existing ones and could not be used together with them.
    """

    _lock = threading.RLock()
    _impl = _DLPackHalDeviceCacheImpl()

    @classmethod
    def get_or_create(cls, dlpack_device: DLPackDevice) -> HalDevice:
        """Returns the device of any driver for the DLPack device type.

        Raises:
            KeyError: If no driver is registered for the type.
            ValueError: If the device does not exist.
        """
        with cls._lock:
            return cls._impl.get_or_create(dlpack_device)

    @classmethod
    def clear(cls) -> None:
        """Clears the cache, so that the driver is selected again."""
        with cls._lock:
            cls._impl.clear()
