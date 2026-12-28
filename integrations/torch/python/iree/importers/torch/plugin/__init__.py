# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Registers the importer for ``torch`` with the compile driver.

The driver imports this module to learn the name of the importer, so torch and
the rest of the package are only imported when the importer is created. Only
this subpackage depends on the driver, the rest of the package works without
it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from iree.core.plugins import hookimpl

if TYPE_CHECKING:
    from iree.compiler.importer.registry import ImporterFactory
    from iree.importers.torch.plugin.importer import TorchImporter


def _create_importer(**kwargs: Any) -> TorchImporter:
    from iree.importers.torch.plugin.importer import TorchImporter

    return TorchImporter(**kwargs)


@hookimpl
def add_importer() -> dict[str, ImporterFactory]:
    return {"torch": _create_importer}
