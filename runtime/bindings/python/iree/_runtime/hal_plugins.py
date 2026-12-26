# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Finds the HAL plugins of installed Python packages.

The native runtime reads ``IREE_DYNAMIC_HAL`` once, when it is imported, so a
package with a HAL plugin cannot rely on being imported first. It declares an
entry point instead, whose function returns pairs of plugin ID and library path::

    [project.entry-points."iree.runtime.hal_plugins"]
    my_driver = "my_package._hal_plugins:hal_plugins"

``discover`` adds the pairs that are not in the variable yet. The native runtime
then validates and loads all of them, so a missing library or different paths for
one ID are import errors.

See runtime/src/iree/hal/drivers/dynamic/README.md.
"""

import importlib.metadata
import os
import sys
from pathlib import Path

ENTRY_POINT_GROUP = "iree.runtime.hal_plugins"
ENVIRONMENT_VARIABLE = "IREE_DYNAMIC_HAL"


def _entry_points():
    """Returns the unique entry points in a defined order."""
    selected = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    unique = {(point.name, point.value): point for point in selected}
    return [unique[key] for key in sorted(unique)]


def _requests(entry_point, native_module_name):
    """Loads one entry point and returns its validated (id, path) requests."""
    try:
        # A generator runs here, not after the checks below.
        plugins = list(entry_point.load()())
    except Exception as error:
        raise ImportError(
            f"HAL plugin entry point '{entry_point.name}' ({entry_point.value}) "
            f"failed: {error}"
        ) from error
    if native_module_name in sys.modules:
        raise ImportError(
            f"HAL plugin entry point '{entry_point.name}' ({entry_point.value}) "
            f"imported the native runtime '{native_module_name}' during "
            "discovery, so its drivers can no longer be registered"
        )
    requests = []
    for plugin in plugins:
        if not isinstance(plugin, (tuple, list)) or len(plugin) != 2:
            raise TypeError(
                f"HAL plugin entry point '{entry_point.name}' must return "
                f"(id, path) pairs, got {plugin!r}"
            )
        plugin_id, path = plugin
        if (
            not isinstance(plugin_id, str)
            or not plugin_id
            or not isinstance(path, (str, os.PathLike))
            or not os.fspath(path)
        ):
            raise TypeError(
                f"HAL plugin entry point '{entry_point.name}' returned an "
                f"invalid request {plugin!r}"
            )
        path = str(Path(path).resolve())
        if "," in path:
            raise ValueError(
                f"HAL plugin entry point '{entry_point.name}' returned the path "
                f"'{path}', which contains a comma"
            )
        requests.append((plugin_id, path))
    return requests


def discover(native_module_name):
    """Adds entry point HAL plugin requests to IREE_DYNAMIC_HAL.

    Must run before the native runtime module ``native_module_name`` is
    imported. Entry points may change the variable themselves. The IREE tools
    started by this process inherit it.
    """
    requests = []
    for entry_point in _entry_points():
        requests.extend(_requests(entry_point, native_module_name))
    if not requests:
        return
    existing = os.environ.get(ENVIRONMENT_VARIABLE, "")
    seen = set()
    for entry in existing.split(","):
        plugin_id, separator, path = entry.partition("=")
        if separator:
            seen.add((plugin_id, str(Path(path).resolve())))
    additions = []
    for request in requests:
        if request not in seen:
            seen.add(request)
            additions.append("=".join(request))
    if additions:
        os.environ[ENVIRONMENT_VARIABLE] = ",".join(
            entry for entry in (existing, *additions) if entry
        )
