# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Finds the HAL plugins of installed Python packages.

See runtime/src/iree/hal/drivers/dynamic/README.md.
"""

import importlib.metadata
import os
import sys

ENTRY_POINT_GROUP = "iree.runtime.hal_plugins"


def add_installed_plugins(native_module_name: str) -> None:
    """Adds the HAL plugins of installed packages to ``IREE_DYNAMIC_HAL``.

    Must run before the native module is imported, which reads the variable
    once. The IREE tools started by this process inherit it.
    """
    plugins = []
    # Sorted, as the order of installed packages is not defined.
    for entry_point in sorted(
        importlib.metadata.entry_points(group=ENTRY_POINT_GROUP),
        key=lambda entry_point: (entry_point.name, entry_point.value),
    ):
        try:
            for plugin_id, path in entry_point.load()():
                path = os.path.realpath(path)
                if "," in path:
                    raise ValueError(f"the path '{path}' contains a comma")
                plugins.append((plugin_id, path))
            if native_module_name in sys.modules:
                raise RuntimeError("it must not import the native runtime")
        except Exception as e:
            raise ImportError(
                f"HAL plugin entry point '{entry_point.name} = {entry_point.value}' "
                f"failed: {type(e).__name__}: {e}"
            ) from e
    if not plugins:
        return
    # Read after the entry points ran, as they may change the variable as well.
    variable = os.environ.get("IREE_DYNAMIC_HAL", "")
    entries = variable.split(",") if variable else []
    # The variable takes precedence over installed packages.
    configured_ids = {entry.partition("=")[0] for entry in entries}
    entries += [
        f"{plugin_id}={path}"
        for plugin_id, path in plugins
        if plugin_id not in configured_ids
    ]
    os.environ["IREE_DYNAMIC_HAL"] = ",".join(entries)
