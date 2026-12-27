# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Hooks through which installed packages add device drivers and tensor types.

A package declares its plugin module in the entry point group
`iree.runtime.plugins` and implements the hooks with `iree.core.plugins.hookimpl`,
see README.md.
"""

from __future__ import annotations

from functools import cache
import sys
from typing import TYPE_CHECKING

from iree.core.plugins import create_plugin_manager, hookspec

if TYPE_CHECKING:
    from pluggy import PluginManager

    from .drivers import Driver
    from .tensor_utils import TensorImporter

__all__ = [
    "add_tensor_importer",
    "get_plugin_manager",
    "register_runtime_drivers",
]


@hookspec
def register_runtime_drivers() -> list[Driver]:
    """Returns drivers to register in the `DriverRegistry`.

    Called on the first use of the registry.
    """
    raise NotImplementedError


@hookspec
def add_tensor_importer() -> dict[type, TensorImporter]:
    """Returns importers for tensor types that need more than their DLPack support.

    The types still have to support DLPack, because it tells where a tensor is.
    Called for each import, so that a plugin can wait for the user to import the
    framework of the type instead of importing it.
    """
    raise NotImplementedError


@cache
def get_plugin_manager() -> PluginManager:
    """Returns the plugin manager with all installed plugins."""
    return create_plugin_manager(sys.modules[__name__], "iree.runtime.plugins")
