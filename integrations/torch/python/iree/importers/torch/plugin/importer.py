# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""The importer that the compile driver uses for PyTorch models."""

import logging
import shutil
from pathlib import Path
from typing import Any

import torch
from iree.compiler.importer import Importer
from iree.compiler.profiling import profiling_region
from iree.compiler.tools.run_pass_pipeline import PassPipelineRunner
from iree.core.result import ImportResult

from iree.importers.torch.decomposition_table import import_decompositions
from iree.importers.torch.exporter import ExportOutput, export
from iree.importers.torch.fx_programs import FxPrograms
from iree.importers.torch.pt2 import import_programs, load_pt2

__all__ = ["TorchImporter"]

logger = logging.getLogger(__name__)


class TorchImporter(Importer):
    """Imports PyTorch models for the compile driver."""

    FRAMEWORK = "torch"

    def import_model(
        self,
        model: Any,
        inputs: tuple[Any, ...] | None = None,
        dynamic_dims: dict[str, Any] | tuple[Any, ...] | list[Any] | None = None,
        async_entrypoints: bool = True,
    ) -> ImportResult:
        """Import a PyTorch model.

        Args:
            model: One of

                * a ``torch.nn.Module``, which is exported with ``inputs``,
                * a ``torch.export.ExportedProgram``,
                * the ``Path`` of a ``.pt2`` file,
                * ``FxPrograms``, such as an ``FxProgramsBuilder``, whose
                  programs become the functions of one module. They are
                  imported as they are, so add them to the builder inside
                  ``import_decompositions()``,
                * the ``ExportOutput`` of an earlier export.
            inputs: The example arguments of a ``torch.nn.Module``.
            dynamic_dims: The dynamic dimensions of ``inputs``, as
                ``dynamic_shapes`` of ``torch.export.export``.
            async_entrypoints: Whether each function also gets an asynchronous
                entry point.
        """
        logger.info("Importing torch model")
        self.input_irpa = None

        # The weights are archived after torch.export and decomposition, so the
        # archive holds the tensors the importer consumes. Tensor subclasses such as
        # torchao's quantized weights are unwrapped into plain tensors by then.
        archive = self._parameter_archive_path()

        if isinstance(model, torch.nn.Module):
            if inputs is None:
                self._raise_import_error(
                    "When importing a PyTorch model, inputs must be "
                    "provided in order to execute tracing."
                )
            with (
                profiling_region("torch.export + torch import"),
                import_decompositions(),
            ):
                exported_model = export(
                    model,
                    args=inputs,
                    dynamic_shapes=dynamic_dims,
                    strict_export=True,
                    import_symbolic_shape_expressions=True,
                    parameter_archive=archive,
                )
            self.input_irpa = exported_model.parameter_archive

        elif isinstance(model, Path):
            if model.suffix != ".pt2":
                self._raise_import_error(
                    f"Only .pt2 files can be imported from a path. Received: {model}"
                )
            with profiling_region("load pt2"):
                program = load_pt2(model)
            exported_model = self._import_exported_program(program)

        elif isinstance(model, torch.export.ExportedProgram):
            exported_model = self._import_exported_program(model)

        elif isinstance(model, FxPrograms):
            if not model.programs:
                self._raise_import_error(
                    "The model has no programs, so the imported module would be empty."
                )
            with profiling_region("torch import"):
                exported_model = export(
                    model,
                    import_symbolic_shape_expressions=True,
                    parameter_archive=archive,
                )
            self.input_irpa = exported_model.parameter_archive

        elif isinstance(model, ExportOutput):
            exported_model = model
            if archive is not None and model.parameter_archive is not None:
                # The parameter encoder needs the archive, and the driver
                # deletes it afterwards, so it gets a copy.
                if archive.exists() and archive.samefile(model.parameter_archive):
                    archive = archive.with_name("weights_copy.irpa")
                shutil.copyfile(model.parameter_archive, archive)
                self.input_irpa = archive

        else:
            allowed_types = (
                x.__name__
                for x in (
                    Path,
                    torch.nn.Module,
                    torch.export.ExportedProgram,
                    FxPrograms,
                    ExportOutput,
                )
            )
            self._raise_import_error(
                "Failed to import PyTorch Model: "
                f"Only {', '.join(allowed_types)} are supported. Received: {type(model)}"
            )

        logger.info("Running Torch to IREE pipeline")
        with profiling_region("write torch-mlir IR"):
            exported_model.save_mlir(self.ir_before_iree_opt)
        self.dump_stage_ir_file("import.01.torch-mlir", self.ir_before_iree_opt)
        # Not ExportOutput.lower_to_iree(): profiling the passes needs iree-opt,
        # and the ExportOutput of the caller stays as it is.
        r = PassPipelineRunner()
        r.builtin_module(
            r.with_args(
                "torch-to-iree", {"emit-async-entry-points": async_entrypoints}
            ),
        ).run_on(
            input=self.ir_before_iree_opt,
            output=self.imported_model,
            label="iree-opt: torch-to-iree",
        )
        self.dump_stage_ir_file("import.02.imported_model", self.imported_model)

        return self._build_import_result()

    def _import_exported_program(
        self, program: torch.export.ExportedProgram
    ) -> ExportOutput:
        archive = self._parameter_archive_path()
        with profiling_region("torch import"):
            exported_model = import_programs(
                {"main": program},
                externalize_parameters=self._externalize_parameters,
                save_parameters_to=archive,
                import_symbolic_shape_expressions=False,
            )
        self.input_irpa = exported_model.parameter_archive
        return exported_model

    def _parameter_archive_path(self) -> Path | None:
        """Where the weights go when they are kept out of the IR, else None.

        The archive must sit directly in the output directory: the import result
        records it relative to that directory.
        """
        if not self._externalize_parameters:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir / "weights.irpa"
