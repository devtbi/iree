# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Functions that load compile results and create a `ModelRuntime` for them."""

from collections.abc import Sequence
import dataclasses
import logging
from pathlib import Path

from iree.core.result import CompileResult

from ._binding import VmInstance, VmModule, parse_flags
from .devices import HalDeviceCache
from .drivers import Driver, DriverList, DriverRegistry
from .model_runtime import ModelRuntime
from .system_api import Config

__all__ = [
    "ModelRuntimeConfig",
    "build_parameter_providers",
    "create_model_runtime",
    "create_model_runtime_from_cfg",
    "get_model_function_names",
    "normalize_driver_input",
    "resolve_compile_output",
]

_LOGGER = logging.getLogger(__name__)


def normalize_driver_input(
    driver: Sequence[Driver] | Driver | None,
    device_lead_allocator: int | None,
) -> tuple[tuple[Driver, ...], int]:
    """
    Normalize driver input and lead allocator.

    Args:
        driver: The driver input to normalize.
        device_lead_allocator: Device index to use as the lead allocator

    Returns:
        A tuple containing the normalized driver tuple and lead allocator index.

    Raises:
        ValueError: If device_lead_allocator is invalid
    """
    if device_lead_allocator is not None and type(device_lead_allocator) is not int:
        raise ValueError("device_lead_allocator must be an integer")
    if driver is None:
        driver = DriverList.CPU
    if isinstance(driver, Driver):
        if device_lead_allocator is not None and device_lead_allocator != 0:
            raise ValueError(
                f"device_lead_allocator is out of range: {device_lead_allocator} <= 0"
            )
        return ((driver,), 0)
    if device_lead_allocator is not None:
        if device_lead_allocator < 0 or device_lead_allocator >= len(driver):
            raise ValueError(
                f"device_lead_allocator is out of range: {device_lead_allocator} < {len(driver)}"
            )
    elif len(driver) > 1:
        raise ValueError(
            "device_lead_allocator must be specified when multiple drivers are provided."
        )
    return (tuple(driver), device_lead_allocator or 0)


def build_parameter_providers(
    encoded_irpa: Path | None = None,
) -> dict[str, Path] | None:
    """Build a parameter providers dict from the encoded irpa path.

    The encoder rewrites the references it hoists to its own ``"encoded"``
    scope and everything it leaves behind stays in the vmfb, so that is the
    only scope a compile result references.

    Args:
        encoded_irpa: Path to the encoded parameter archive (``output.irpa``).

    Returns:
        A mapping of scope names to parameter file paths, or ``None`` when
        no parameters are provided.
    """
    if encoded_irpa is None:
        return None
    return {"encoded": encoded_irpa}


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelRuntimeConfig:
    """Everything that is needed to load a compiled model on its devices."""

    model_vmfb: Path
    drivers: tuple[Driver, ...]
    device_lead_allocator: int
    parameter_providers: dict[str, Path] | None
    entry_function_name: str | None = None
    runtime_flags: list[str] | None = None
    compile_result: CompileResult | None = None


def resolve_compile_output(
    *,
    output: CompileResult | str | Path,
    drivers: Sequence[Driver] | Driver | None = None,
    device_lead_allocator: int | None = None,
    parameter_providers: dict[str, Path] | None = None,
    entry_function_name: str | None = None,
) -> ModelRuntimeConfig:
    """
    Resolve a compile output to a vmfb and parameter providers.

    It accepts either a ``metadata.json`` produced by
    ``iree.compiler.driver.compile()`` or a direct ``.vmfb`` path, and returns
    everything needed for execution.
    """
    if isinstance(output, str):
        output = Path(output)

    # Resolve to compile result if applicable
    if isinstance(output, Path):
        output = output.resolve()
        if not CompileResult.is_metadata(output):
            norm_driver, norm_lead_allocator = normalize_driver_input(
                drivers, device_lead_allocator
            )
            return ModelRuntimeConfig(
                model_vmfb=output,
                drivers=norm_driver,
                device_lead_allocator=norm_lead_allocator,
                parameter_providers=parameter_providers,
                entry_function_name=entry_function_name,
                compile_result=None,
            )
        output = CompileResult.load(output)

    if drivers is None:
        drivers = tuple(
            DriverRegistry.get_driver(d) for d in output.compile_config.drivers
        )
    device_lead_allocator = (
        output.compile_config.device_lead_allocator
        if device_lead_allocator is None
        else device_lead_allocator
    )
    norm_driver, norm_lead_allocator = normalize_driver_input(
        drivers, device_lead_allocator
    )

    if parameter_providers is None:
        providers = build_parameter_providers(output.encoded_irpa)
    else:
        providers = parameter_providers

    # An explicitly passed entry_function_name takes precedence over the one
    # recorded in the compile metadata.
    if entry_function_name is None:
        entry_function_name = output.entry_function_name

    return ModelRuntimeConfig(
        model_vmfb=output.vmfb,
        drivers=norm_driver,
        device_lead_allocator=norm_lead_allocator,
        parameter_providers=providers,
        entry_function_name=entry_function_name,
        runtime_flags=output.compile_config.runtime_flags,
        compile_result=output,
    )


def create_model_runtime(
    model: CompileResult | str | Path,
    driver: Sequence[Driver] | Driver | None = None,
    device_lead_allocator: int | None = None,
    parameter_providers: dict[str, Path] | None = None,
    entry_function_name: str | None = None,
) -> ModelRuntime:
    """Create ModelRuntime for a compile result or a compiled model.

    Args:
        model: The model to create the runtime for.
        driver: The runtime driver to use for model execution
        device_lead_allocator: Device index to use as the lead allocator
        parameter_providers: Mapping of scope names to parameter file paths.
            When *model* is ``CompileResult`` and this is ``None``,
            providers are built automatically from the compile result's irpa
            paths.
        entry_function_name: Name of the model's entry function. When ``None``,
            the name recorded in the compile metadata is used if available.
            ModelRuntime.get_entry_function() uses it to look up the function.

    Returns:
        ModelRuntime: Configured runtime instance

    Raises:
        ValueError: If device_lead_allocator is invalid
    """
    rt_config = resolve_compile_output(
        output=model,
        drivers=driver,
        device_lead_allocator=device_lead_allocator,
        parameter_providers=parameter_providers,
        entry_function_name=entry_function_name,
    )
    return create_model_runtime_from_cfg(rt_config)


def create_model_runtime_from_cfg(cfg: ModelRuntimeConfig) -> ModelRuntime:
    """Create ModelRuntime from the runtime configuration

    Args:
        cfg: The runtime configuration to create the runtime for.

    Returns:
        ModelRuntime: Configured runtime instance
    """
    drivers = cfg.drivers
    if len(drivers) == 0:
        raise ValueError("at least one driver is required; got 0")
    if type(cfg.device_lead_allocator) is not int:
        raise ValueError("device_lead_allocator must be an integer")
    if cfg.device_lead_allocator < 0 or cfg.device_lead_allocator >= len(drivers):
        raise ValueError(
            f"device_lead_allocator is out of range: "
            f"{cfg.device_lead_allocator} < {len(drivers)}"
        )

    # Set the runtime flags if provided. They apply to the whole process.
    if cfg.runtime_flags:
        _LOGGER.debug("Setting iree.runtime flags: %s", " ".join(cfg.runtime_flags))
        parse_flags(*cfg.runtime_flags)

    devices = tuple(HalDeviceCache.get_default(driver) for driver in drivers)
    if len(devices) == 1:
        config = Config(device=devices[0])
    else:
        config = Config(
            devices=devices, device_lead_allocator=cfg.device_lead_allocator
        )
    return ModelRuntime(
        cfg.model_vmfb,
        config=config,
        parameter_providers=cfg.parameter_providers,
        entry_function_name=cfg.entry_function_name,
    )


def get_model_function_names(compiled_model: Path) -> list[str]:
    """
    Get the function names from a compiled model file.

    Map the compiled model to memory.
    Do not execute anything from it.
    Extract the function names and return them.

    This function can be used on a model even if the current machine does not
    have a driver to execute (or even begin executing) the model. In this case,
    instantiating ModelRuntime() and calling .get_function_names() does not
    work, because ModelRuntime tries to start executing the model on
    instantiation, and this fails because the driver is not available.
    """
    instance = VmInstance()
    module = VmModule.mmap(instance, str(compiled_model))
    return module.function_names
