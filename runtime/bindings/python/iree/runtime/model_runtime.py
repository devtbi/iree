# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Compiled models that are loaded on devices."""

from pathlib import Path

from ._binding import (
    HalDevice,
    ParameterIndex,
    VmModule,
    create_io_parameters_module,
)
from .devices import HalDeviceCache, driver_from_hal_device
from .drivers import Driver, DriverRegistry
from .exceptions import ModelRuntimeError, catch_errors
from .model_function import ModelFunction
from .system_api import Config, load_vm_modules

__all__ = ["ModelRuntime", "default_device"]


def default_device(driver: Driver | str) -> HalDevice:
    """Returns the cached default device of a driver."""
    if isinstance(driver, str):
        driver = DriverRegistry.get_driver(driver)
    return HalDeviceCache.get_default(driver)


class ModelRuntime:
    """
    This class provides an interface for loading and managing compiled models.

    Args:
        model:
            The model to run. Either a path to a file containing the model or a
            bytes object
        config: The IREE runtime config to use for model execution.
        parameter_providers: A mapping of
            scope names to parameter file paths. Each entry creates a
            parameter provider for the given scope. Defaults to None.
        entry_function_name: Name of the model's entry function, recorded by
            the importer in metadata.json.

    Raises:
        ModelRuntimeError: If the model cannot be loaded.

    Note:
        To load a compile result, use
        iree.runtime.model_loading.create_model_runtime() instead.
    """

    @catch_errors("Failed to load model")
    def __init__(
        self,
        model: bytes | Path,
        config: Config,
        parameter_providers: dict[str, Path] | None = None,
        entry_function_name: str | None = None,
    ):
        self._config = config
        self._entry_function_name = entry_function_name
        modules = []

        if parameter_providers:
            providers = []
            for scope, path in parameter_providers.items():
                index = ParameterIndex()
                # Use a file-descriptor-backed handle so the HAL streams reads
                # on demand and does not double the memory requirements. The
                # fd is opened for async I/O ("file_async") so HALs that require
                # a proactor-backed async file handle for io_parameters.load
                # (e.g. the Vulkan driver) can import it.
                index.load(str(path), mode="file_async")
                providers.append(index.create_provider(scope=scope))
            param_module = create_io_parameters_module(
                self._config.vm_instance,
                *providers,
            )
            modules.append(param_module)

        if isinstance(model, Path):
            modules.append(VmModule.mmap(self._config.vm_instance, str(model)))
        elif isinstance(model, bytes):
            modules.append(VmModule.copy_buffer(self._config.vm_instance, model))
        else:
            raise TypeError(f"model must be a Path or bytes, got {type(model)}")

        self.vm_modules = load_vm_modules(*modules, config=self._config)

    def get_function_names(self) -> list[str]:
        return self.vm_modules[-1].vm_module.function_names

    @property
    def config(self) -> Config:
        return self._config

    @property
    def device(self) -> HalDevice:
        return self._config.device

    @property
    def devices(self) -> tuple[HalDevice, ...]:
        return self._config.devices

    @property
    def driver(self) -> Driver:
        return driver_from_hal_device(self.device)

    def get_function_by_name(self, name: str) -> ModelFunction:
        func_names = self.get_function_names()
        if name not in func_names:
            raise ModelRuntimeError(
                f"Function '{name}' not found in the loaded model. "
                f"Available functions: {func_names}",
            )
        return ModelFunction(self.vm_modules[-1], name)

    def get_entry_function(self) -> ModelFunction:
        if self._entry_function_name is None:
            raise ModelRuntimeError(
                "No entry function name was provided. Pass entry_function_name "
                f"explicitly. Available functions: {self.get_function_names()}"
            )
        return self.get_function_by_name(self._entry_function_name)
