# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Import of PyTorch programs into IREE.

The exports are loaded on first access. The compile driver imports this package
to find its plugin, also when it runs another importer, and must not import
torch for that.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from iree.importers.torch.decomposition_table import (
        import_decomposition_table,
        import_decompositions,
        register_import_decomposition,
    )
    from iree.importers.torch.decompositions import (
        current_aot_decompositions,
        extend_aot_decompositions,
    )
    from iree.importers.torch.export_context import ExportContext
    from iree.importers.torch.exporter import ExportOutput, export
    from iree.importers.torch.fx_programs import (
        FxPrograms,
        FxProgramsBuilder,
        SharedStateTensor,
    )
    from iree.importers.torch.params import (
        ParameterArchive,
        ParameterArchiveBuilder,
        ParameterArchiveEntry,
        externalize_exported_programs,
        save_module_parameters,
    )
    from iree.importers.torch.pt2 import (
        import_programs,
        load_pt2,
        share_program_tensors,
    )

__all__ = [
    "ExportContext",
    "ExportOutput",
    "FxPrograms",
    "FxProgramsBuilder",
    "ParameterArchive",
    "ParameterArchiveBuilder",
    "ParameterArchiveEntry",
    "SharedStateTensor",
    "current_aot_decompositions",
    "export",
    "extend_aot_decompositions",
    "externalize_exported_programs",
    "import_decomposition_table",
    "import_decompositions",
    "import_programs",
    "load_pt2",
    "register_import_decomposition",
    "save_module_parameters",
    "share_program_tensors",
]

# The submodule that defines each export.
_SUBMODULES = {
    "ExportContext": "export_context",
    "ExportOutput": "exporter",
    "FxPrograms": "fx_programs",
    "FxProgramsBuilder": "fx_programs",
    "ParameterArchive": "params",
    "ParameterArchiveBuilder": "params",
    "ParameterArchiveEntry": "params",
    "SharedStateTensor": "fx_programs",
    "current_aot_decompositions": "decompositions",
    "export": "exporter",
    "extend_aot_decompositions": "decompositions",
    "externalize_exported_programs": "params",
    "import_decomposition_table": "decomposition_table",
    "import_decompositions": "decomposition_table",
    "import_programs": "pt2",
    "load_pt2": "pt2",
    "register_import_decomposition": "decomposition_table",
    "save_module_parameters": "params",
    "share_program_tensors": "pt2",
}


def __getattr__(name: str) -> Any:
    is_submodule = name in _SUBMODULES.values()
    if not is_submodule and name not in _SUBMODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name = f"{__name__}.{name if is_submodule else _SUBMODULES[name]}"
    try:
        module = importlib.import_module(module_name)
    except AttributeError as e:
        # An import statement drops an AttributeError and only reports that it
        # cannot import the name.
        raise ImportError(f"cannot import {module_name}: {e}") from e
    value = module if is_submodule else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_SUBMODULES, *_SUBMODULES.values()})
