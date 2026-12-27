# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""HAL drivers and the DLPack device types of their devices."""

import abc
import dataclasses
import enum
import threading

__all__ = [
    "DLDeviceType",
    "Driver",
    "DriverData",
    "DriverList",
    "DriverRegistry",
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


class Driver(abc.ABC):
    """Interface for the properties of a HAL driver.

    Drivers with the same identifier are equal.
    """

    @abc.abstractmethod
    def get_id(self) -> str:
        """Returns the name of the HAL driver, such as `local-task`."""

    def is_cpu(self) -> bool:
        """Returns whether the devices have the DLPack type CPU."""
        return self.get_dltype() == DLDeviceType.CPU

    @abc.abstractmethod
    def get_dltype(self) -> DLDeviceType | int:
        """Returns the DLPack type of the devices.

        It is an int for types in `dlpack.h` that `DLDeviceType` does not have.
        """

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Driver):
            return NotImplemented
        return self.get_id() == other.get_id()

    def __hash__(self) -> int:
        return hash(self.get_id())

    def __str__(self) -> str:
        return self.get_id()


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class DriverData(Driver):
    """A driver with fixed properties."""

    driver_id: str
    dlpack_type: DLDeviceType | int

    def get_id(self) -> str:
        return self.driver_id

    def get_dltype(self) -> DLDeviceType | int:
        return self.dlpack_type


class DriverList:
    """The drivers in IREE."""

    CPU = DriverData(driver_id="local-task", dlpack_type=DLDeviceType.CPU)
    CPU_SYNC = DriverData(driver_id="local-sync", dlpack_type=DLDeviceType.CPU)
    VULKAN = DriverData(driver_id="vulkan", dlpack_type=DLDeviceType.VULKAN)
    METAL = DriverData(driver_id="metal", dlpack_type=DLDeviceType.METAL)
    CUDA = DriverData(driver_id="cuda", dlpack_type=DLDeviceType.CUDA)
    AMDGPU = DriverData(driver_id="amdgpu", dlpack_type=DLDeviceType.ROCM)
    HIP = DriverData(driver_id="hip", dlpack_type=DLDeviceType.ROCM)


class DriverRegistry:
    """The drivers whose devices can hold a `DeviceTensor`.

    Its first use registers the drivers of the installed plugins, see
    `iree.runtime.plugins`.
    """

    _registry: dict[str, Driver] = {
        driver.get_id(): driver
        for driver in (
            DriverList.CPU,
            DriverList.CPU_SYNC,
            DriverList.VULKAN,
            DriverList.METAL,
            DriverList.CUDA,
            DriverList.AMDGPU,
            DriverList.HIP,
        )
    }

    # Several drivers can have the same device type, this is the one to use for it.
    _dlpack_to_driver_map: dict[int, Driver] = {
        driver.get_dltype(): driver
        for driver in (
            DriverList.CPU,
            DriverList.VULKAN,
            DriverList.METAL,
            DriverList.CUDA,
            DriverList.AMDGPU,
        )
    }

    _plugins_loaded = False
    _lock = threading.Lock()
    # `active` is set in a thread that loads the plugins, which may use the registry.
    _loading = threading.local()

    @classmethod
    def get_driver(cls, driver_id: str) -> Driver:
        """Returns the driver with an identifier.

        Raises:
            KeyError: If the driver is not registered.
        """
        cls._load_plugins()
        driver = cls._registry.get(driver_id)
        if driver is None:
            raise KeyError(
                f"Driver '{driver_id}' not found in registry, got: "
                f"{list(cls._registry)}"
            )
        return driver

    @classmethod
    def get_drivers(cls) -> tuple[Driver, ...]:
        """Returns all registered drivers."""
        cls._load_plugins()
        return tuple(cls._registry.values())

    @classmethod
    def get_any_driver_for_dltype(cls, dlpack_type: DLDeviceType | int) -> Driver:
        """Returns a driver for a DLPack device type.

        Raises:
            KeyError: If no driver is registered for the type.
        """
        cls._load_plugins()
        driver = cls._dlpack_to_driver_map.get(dlpack_type)
        if driver is None:
            raise KeyError(
                "No driver found for DLPack device type "
                f"'{device_type_name(dlpack_type)}'"
            )
        return driver

    @classmethod
    def register_driver(cls, driver: Driver) -> None:
        """Registers a driver, also as the one to use for its device type.

        It replaces a driver with the same identifier.
        """
        # First, because their drivers would replace this one otherwise.
        cls._load_plugins()
        cls._register(driver, driver.get_id(), driver.get_dltype())

    @classmethod
    def _register(
        cls, driver: Driver, driver_id: str, dlpack_type: DLDeviceType | int
    ) -> None:
        cls._registry[driver_id] = driver
        cls._dlpack_to_driver_map[dlpack_type] = driver

    @classmethod
    def _load_plugins(cls) -> None:
        """Registers the drivers of all plugins, or none if one of them fails."""
        if cls._plugins_loaded or getattr(cls._loading, "active", False):
            return
        # Not at the top, because `import iree.runtime` does not need `iree.core`.
        from .plugins import get_plugin_manager

        cls._loading.active = True
        try:
            # Without the lock: a thread that imports a plugin module could wait for
            # it, while this one waits for the import. Two threads may both call the
            # hooks, the first result is used.
            manager = get_plugin_manager()
            drivers = [
                (driver, driver.get_id(), driver.get_dltype())
                for plugin_drivers in manager.hook.register_runtime_drivers()
                for driver in plugin_drivers
            ]
        except Exception as e:
            # A KeyError would look like an unknown driver.
            raise RuntimeError("Cannot register the drivers of a plugin") from e
        finally:
            cls._loading.active = False
        with cls._lock:
            if not cls._plugins_loaded:
                for driver in drivers:
                    cls._register(*driver)
                cls._plugins_loaded = True
