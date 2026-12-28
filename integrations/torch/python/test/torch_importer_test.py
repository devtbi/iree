# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for the importer of the compile driver plugin."""

import re
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from iree.compiler.ir import Context, Module
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
from torchao.quantization.quant_primitives import MappingType

from iree.importers.torch import (
    FxPrograms,
    FxProgramsBuilder,
    ParameterArchive,
    export,
    import_decompositions,
)
from iree.importers.torch.plugin.importer import TorchImporter
from iree.importers.torch.support.tensor_traits import ExternalTensorTrait


class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.branch1 = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU())

    def forward(self, x1):
        out1 = self.branch1(x1)
        return out1


def test_torch_importer(tmp_path: Path):
    example_args = (torch.randn(3, 2),)

    torch_importer = TorchImporter(output_dir=tmp_path)
    dump_dir = tmp_path / "dump"
    torch_importer.set_dump_compilation_phases_to(dump_dir)
    torch_importer.import_model(M(), example_args)
    assert torch_importer.get_model_location
    asm_path = torch_importer.get_model_location()
    assert asm_path.exists()
    with Context() as ctx:
        asm = str(Module.parse(asm_path.read_bytes(), ctx))
    assert "tensor<3x2xf32>" in asm
    assert "linalg.matmul" in asm
    assert (dump_dir / "import.01.torch-mlir.mlir").exists()
    assert (dump_dir / "import.02.imported_model.mlir").exists()


def test_torch_importer_externalizes_weights_when_parameters_are_encoded(
    tmp_path: Path,
):
    importer = TorchImporter(output_dir=tmp_path, externalize_parameters=True)
    result = importer.import_model(M(), (torch.randn(3, 2),))

    archive = tmp_path / "weights.irpa"
    assert result.input_irpa == archive
    assert archive.exists()


def test_torch_importer_inlines_weights_without_externalization(tmp_path: Path):
    importer = TorchImporter(output_dir=tmp_path)
    result = importer.import_model(M(), (torch.randn(3, 2),))

    assert result.input_irpa is None
    assert not (tmp_path / "weights.irpa").exists()


def test_torch_importer_exports_in_strict_mode(tmp_path: Path):
    with patch.object(torch.export, "export", wraps=torch.export.export) as mock:
        TorchImporter(output_dir=tmp_path).import_model(M(), (torch.randn(3, 2),))
    assert mock.call_args.kwargs["strict"] is True


def test_torch_importer_missing_inputs(tmp_path: Path):
    torch_importer = TorchImporter(output_dir=tmp_path)
    with pytest.raises(ValueError) as error:
        torch_importer.import_model(M())
    error.match(
        (
            "When importing a PyTorch model, inputs must be provided in order to "
            "execute tracing."
        ),
    )


def test_torch_importer_exported_program(tmp_path: Path):
    example_args = (torch.randn(3, 2),)

    # Use a Torch Exported Program as an input
    torch_importer = TorchImporter(output_dir=tmp_path)
    exported_program = torch.export.export(M(), example_args)
    torch_importer.import_model(exported_program)
    operation = torch_importer.get_model_as_operation()
    asm = operation.get_asm()
    assert "tensor<3x2xf32>" in asm
    assert "linalg.matmul" in asm


def test_torch_importer_imports_pt2_file(tmp_path: Path):
    model_path = tmp_path / "model.pt2"
    torch.export.save(torch.export.export(M(), (torch.randn(3, 2),)), model_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    importer = TorchImporter(output_dir=output_dir)
    result = importer.import_model(model_path)

    with Context() as ctx:
        asm = str(Module.parse(result.imported_model.read_bytes(), ctx))
    assert "@main$async" in asm
    assert "tensor<3x2xf32>" in asm
    assert "linalg.matmul" in asm
    assert result.input_irpa is None


def test_torch_importer_externalizes_weights_of_pt2_file(tmp_path: Path):
    model_path = tmp_path / "model.pt2"
    torch.export.save(torch.export.export(M(), (torch.randn(3, 2),)), model_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    importer = TorchImporter(output_dir=output_dir, externalize_parameters=True)
    result = importer.import_model(model_path)

    archive = output_dir / "weights.irpa"
    assert result.input_irpa == archive
    assert archive.exists()
    with Context() as ctx:
        asm = str(Module.parse(result.imported_model.read_bytes(), ctx))
    assert '#flow.parameter.named<"model"::"branch1.0.weight">' in asm
    assert '#flow.parameter.named<"model"::"branch1.0.bias">' in asm


def test_torch_importer_externalizes_weights_of_exported_program(tmp_path: Path):
    program = torch.export.export(M(), (torch.randn(3, 2),))

    importer = TorchImporter(output_dir=tmp_path, externalize_parameters=True)
    result = importer.import_model(program)

    assert result.input_irpa == tmp_path / "weights.irpa"
    assert (tmp_path / "weights.irpa").exists()


def test_torch_importer_rejects_path_that_is_not_pt2(tmp_path: Path):
    importer = TorchImporter(output_dir=tmp_path)

    with pytest.raises(ValueError, match="Only .pt2 files can be imported"):
        importer.import_model(tmp_path / "model.onnx")


def test_dynamic_torch_importer(tmp_path: Path):
    example_args = (torch.randn(3, 2),)

    batch = torch.export.Dim("batch")

    torch_importer = TorchImporter(output_dir=tmp_path)
    torch_importer.import_model(M(), example_args, [{0: batch}])
    assert torch_importer.get_model_location
    asm_path = torch_importer.get_model_location()
    assert asm_path.exists()
    with Context() as ctx:
        asm = str(Module.parse(asm_path.read_bytes(), ctx))
    assert "tensor<?x2xf32>" in asm
    assert "linalg.matmul" in asm


class M_multiple(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.branch1 = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU())

    def forward(self, x1, x2):
        out1 = self.branch1(x1)
        out2 = self.branch1(x2)
        return torch.concat((out1, out2))


def test_torch_multiple_inputs_importer(tmp_path: Path):
    example_args = (torch.randn(3, 2), torch.randn(5, 2))

    torch_importer = TorchImporter(output_dir=tmp_path)
    torch_importer.import_model(M_multiple(), example_args)
    assert torch_importer.get_model_location
    asm_path = torch_importer.get_model_location()
    assert asm_path.exists()
    with Context() as ctx:
        asm = str(Module.parse(asm_path.read_bytes(), ctx))
    assert "tensor<3x2xf32>" in asm
    assert "tensor<5x2xf32>" in asm
    assert "linalg.matmul" in asm
    assert "tensor.concat" in asm


def test_dynamic_torch_multiple_inputs_importer(tmp_path: Path):
    example_args = (torch.randn(3, 2), torch.randn(5, 2))

    batch = torch.export.Dim("batch", max=24)
    batch2 = batch + 2

    torch_importer = TorchImporter(output_dir=tmp_path)
    torch_importer.import_model(M_multiple(), example_args, [{0: batch}, {0: batch2}])
    assert torch_importer.get_model_location
    asm_path = torch_importer.get_model_location()
    assert asm_path.exists()
    with Context() as ctx:
        asm = str(Module.parse(asm_path.read_bytes(), ctx))
    assert "tensor<?x2xf32>" in asm
    assert "linalg.matmul" in asm
    assert "tensor.concat" in asm


def _add_function(builder: FxProgramsBuilder, function, name: str, args) -> None:
    with import_decompositions():
        builder.export_program(function, name=name, args=args, strict=False)


def test_torch_importer_import_aot_output(tmp_path: Path):
    example_args = (torch.randn(3, 2),)

    model = M()
    fxb = FxProgramsBuilder(model)
    _add_function(fxb, M.forward, "main", example_args)
    exported = export(fxb)

    torch_importer = TorchImporter(output_dir=tmp_path)
    torch_importer.import_model(exported, example_args)
    assert torch_importer.get_model_location
    asm_path = torch_importer.get_model_location()
    assert asm_path.exists()
    with Context() as ctx:
        asm = str(Module.parse(asm_path.read_bytes(), ctx))
    assert "tensor<3x2xf32>" in asm
    assert "linalg.matmul" in asm


# Weights are archived after torch.export and decomposition, so the
# archive and the IR hold the tensors the importer consumes: for torchao int8
# weights, the unwrapped int8 data and scales instead of the Int8Tensor wrapper.


def _int8_dynamic(model: torch.nn.Module) -> torch.nn.Module:
    """Quantizes the weights and, per batch, the activations to int8."""
    quantize_(
        model,
        Int8DynamicActivationInt8WeightConfig(act_mapping_type=MappingType.SYMMETRIC),
    )
    return model


def _import(model, args, output_dir: Path, *, externalize: bool = True, **kwargs):
    output_dir.mkdir(parents=True, exist_ok=True)
    importer = TorchImporter(output_dir=output_dir, externalize_parameters=externalize)
    result = importer.import_model(model, args, **kwargs)
    return importer, result


def _archive(path: Path) -> dict[str, torch.Tensor]:
    return {key: entry.as_tensor() for key, entry in ParameterArchive(path).items()}


def _imported_asm(importer: TorchImporter) -> str:
    with Context() as ctx:
        return str(Module.parse(importer.get_model_location().read_bytes(), ctx))


def _globals(asm: str) -> list[str]:
    return [line.strip() for line in asm.splitlines() if "util.global private" in line]


def _named_parameters(asm: str) -> set[str]:
    return set(re.findall(r'#flow\.parameter\.named<"model"::"([^"]+)">', asm))


def test_torch_importer_externalizes_int8_dynamic_weights_after_decomposition(
    tmp_path: Path,
):
    torch.manual_seed(0)
    model = _int8_dynamic(
        torch.nn.Sequential(
            torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 8)
        ).eval()
    )
    importer, result = _import(model, (torch.randn(4, 64),), tmp_path)

    assert result.input_irpa == tmp_path / "weights.irpa"
    archive = _archive(result.input_irpa)
    for name in ("0", "2"):
        linear = model.get_submodule(name)
        components, _ = linear.weight.__tensor_flatten__()
        for index, component in enumerate(components):
            stored = archive[f"{name}.parametrizations.weight.original{index}"]
            expected = getattr(linear.weight, component)
            assert stored.dtype == expected.dtype, component
            assert torch.equal(stored, expected), component
        assert torch.equal(archive[f"{name}.bias"], linear.bias)

    asm = _imported_asm(importer)
    assert (
        '#flow.parameter.named<"model"::"0.parametrizations.weight.original0">'
        " : tensor<64x64xi8>" in asm
    )
    assert (
        '#flow.parameter.named<"model"::"0.parametrizations.weight.original1">'
        " : tensor<64x1xf32>" in asm
    )
    # No weight is inlined, and every reference resolves to an archive entry.
    for line in _globals(asm):
        if "parametrizations" in line or ".bias" in line:
            assert "#flow.parameter.named" in line, line
    assert _named_parameters(asm) <= set(archive)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16], ids=str
)
def test_torch_importer_externalizes_float_weights_by_module_name(
    tmp_path: Path, dtype: torch.dtype
):
    model = M().to(dtype)
    importer, result = _import(model, (torch.randn(3, 2, dtype=dtype),), tmp_path)

    archive = _archive(result.input_irpa)
    assert set(archive) == set(model.state_dict())
    for key, value in model.state_dict().items():
        assert archive[key].dtype == dtype
        assert torch.equal(archive[key], value), key
    assert _named_parameters(_imported_asm(importer)) == set(archive)


class StateKinds(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(8, 8)
        self.b = torch.nn.Linear(8, 8)
        self.b.weight = self.a.weight
        self.c = torch.nn.Linear(8, 8)
        with torch.no_grad():
            self.c.weight.copy_(self.a.weight)
        self.scalar = torch.nn.Parameter(torch.tensor(1.5))
        self.transposed = torch.nn.Parameter(torch.randn(8, 4).t())
        self.register_buffer("persistent", torch.randn(8))
        self.register_buffer("transient", torch.randn(8), persistent=False)
        self.register_buffer("steps", torch.zeros(8))
        self.register_buffer("mask", torch.arange(8) % 2 == 0)
        self.offsets = torch.randn(8)

    def forward(self, x):
        self.steps.add_(1.0)
        y = self.b(self.a(x)) + self.c(x) + x[:, :4] @ self.transposed
        y = y * self.scalar + self.persistent + self.transient + self.steps
        return torch.where(self.mask, y, self.offsets)


def test_torch_importer_externalizes_only_immutable_weights(tmp_path: Path):
    torch.manual_seed(0)
    model = StateKinds().eval()
    importer, result = _import(model, (torch.randn(2, 8),), tmp_path)

    archive = _archive(result.input_irpa)
    # The tied weight is one tensor and gets one entry. Equal values in a
    # distinct tensor still get their own.
    assert len({"a.weight", "b.weight"} & set(archive)) == 1
    assert "c.weight" in archive
    assert archive["scalar"].shape == () and torch.equal(
        archive["scalar"], model.scalar
    )
    assert torch.equal(archive["transposed"], model.transposed)
    assert torch.equal(archive["persistent"], model.persistent)
    # Mutated buffers are state, non-persistent buffers and constants are not
    # saved with the model, and bool tensors are copied before import.
    for key in ("steps", "transient", "mask", "offsets"):
        assert key not in archive, key

    asm = _imported_asm(importer)
    assert _named_parameters(asm) <= set(archive)
    mutable = [line for line in _globals(asm) if "mutable" in line]
    assert mutable and all("#flow.parameter.named" not in g for g in mutable)


def test_torch_importer_externalizes_with_dynamic_dims(tmp_path: Path):
    model = _int8_dynamic(torch.nn.Sequential(torch.nn.Linear(16, 16)).eval())
    batch = torch.export.Dim("batch")
    importer, result = _import(
        model, (torch.randn(3, 16),), tmp_path, dynamic_dims=[{0: batch}]
    )

    asm = _imported_asm(importer)
    assert "tensor<?x16xf32>" in asm
    assert "0.parametrizations.weight.original0" in _named_parameters(asm)
    assert result.input_irpa is not None


class Parameterless(torch.nn.Module):
    def forward(self, x):
        return x * 2.0


def test_torch_importer_writes_no_archive_without_weights(tmp_path: Path):
    _, result = _import(Parameterless(), (torch.randn(3),), tmp_path)

    assert result.input_irpa is None
    assert not (tmp_path / "weights.irpa").exists()


def test_torch_importer_reimports_without_leftover_external_marks(tmp_path: Path):
    model = _int8_dynamic(torch.nn.Sequential(torch.nn.Linear(32, 16)).eval())
    args = (torch.randn(2, 32),)
    first, first_result = _import(model, args, tmp_path / "first")
    second, second_result = _import(model, args, tmp_path / "second")
    assert (
        _archive(first_result.input_irpa).keys()
        == _archive(second_result.input_irpa).keys()
    )
    assert _named_parameters(_imported_asm(first)) == _named_parameters(
        _imported_asm(second)
    )

    # Float parameters are the model's own tensors: the external marks must not
    # outlive the import, or an import without externalization still refers to
    # an archive that is never written.
    float_model = M()
    _import(float_model, (torch.randn(3, 2),), tmp_path / "float")
    assert all(ExternalTensorTrait.get(p) is None for p in float_model.parameters())
    inline, inline_result = _import(
        float_model, (torch.randn(3, 2),), tmp_path / "inline", externalize=False
    )
    assert inline_result.input_irpa is None
    assert not _named_parameters(_imported_asm(inline))


class TwoEntries(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(16, 16)

    def first(self, x):
        return self.linear(x)

    def second(self, x):
        return self.linear(x) * 2.0


def test_torch_importer_archives_weights_shared_by_entry_points_once(
    tmp_path: Path,
):
    model = _int8_dynamic(TwoEntries().eval())
    builder = FxProgramsBuilder(model)
    _add_function(builder, TwoEntries.first, "first", (torch.randn(2, 16),))
    _add_function(builder, TwoEntries.second, "second", (torch.randn(3, 16),))
    importer = TorchImporter(output_dir=tmp_path, externalize_parameters=True)
    result = importer.import_model(builder)

    archive = _archive(result.input_irpa)
    assert "root.linear.parametrizations.weight.original0" in archive
    assert "root.linear.bias" in archive
    asm = _imported_asm(importer)
    external = [g for g in _globals(asm) if "#flow.parameter.named" in g]
    # One global per archived weight, loaded by both entry points.
    assert len(external) == len(_named_parameters(asm))
    assert not any("$" in g.split("=")[0] for g in external)


def _exported_functions(asm: str) -> set[str]:
    return set(re.findall(r"util\.func public @([\w$]+)", asm))


@pytest.mark.parametrize("async_entrypoints", [True, False])
def test_torch_importer_async_entry_points(tmp_path: Path, async_entrypoints: bool):
    importer = TorchImporter(output_dir=tmp_path)
    importer.import_model(
        M(), (torch.randn(3, 2),), async_entrypoints=async_entrypoints
    )

    functions = _exported_functions(_imported_asm(importer))
    assert functions == ({"main", "main$async"} if async_entrypoints else {"main"})


def test_torch_importer_imports_symbolic_shapes(tmp_path: Path):
    args, dynamic_dims = (torch.randn(3, 2),), [{0: torch.export.Dim("batch")}]
    program = torch.export.export(M(), args, dynamic_shapes=dynamic_dims)

    def import_to_torch_dialect(name: str, *inputs) -> str:
        importer = TorchImporter(output_dir=tmp_path)
        importer.set_dump_compilation_phases_to(tmp_path / name)
        importer.import_model(*inputs)
        return (tmp_path / name / "import.01.torch-mlir.mlir").read_text()

    from_module = import_to_torch_dialect("module", M(), args, dynamic_dims)
    from_program = import_to_torch_dialect("program", program)
    assert "torch.bind_symbolic_shape" in from_module
    assert "torch.bind_symbolic_shape" not in from_program


def test_torch_importer_rejects_empty_programs(tmp_path: Path):
    importer = TorchImporter(output_dir=tmp_path)
    for programs in (FxPrograms(), FxProgramsBuilder(M())):
        with pytest.raises(ValueError, match="has no programs"):
            importer.import_model(programs)


def test_torch_importer_rejects_other_types(tmp_path: Path):
    importer = TorchImporter(output_dir=tmp_path)
    with pytest.raises(ValueError, match="Received: <class 'int'>"):
        importer.import_model(3)


def test_torch_importer_does_not_change_the_export_output(tmp_path: Path):
    with import_decompositions():
        exported = export(M(), args=(torch.randn(3, 2),))
    before = str(exported.mlir_module)

    TorchImporter(output_dir=tmp_path).import_model(exported)

    assert str(exported.mlir_module) == before


def _export_with_archive(archive: Path):
    with import_decompositions():
        return export(M(), args=(torch.randn(3, 2),), parameter_archive=archive)


def test_torch_importer_copies_the_archive_of_an_export_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    exported_dir = tmp_path / "exported"
    exported_dir.mkdir()
    monkeypatch.chdir(exported_dir)
    exported = _export_with_archive(Path("model.irpa"))
    # The driver changes the directory as well.
    monkeypatch.chdir(tmp_path)

    importer, result = _import(exported, None, tmp_path / "imported")

    assert result.input_irpa == tmp_path / "imported" / "weights.irpa"
    assert set(_archive(result.input_irpa)) == _named_parameters(
        _imported_asm(importer)
    )
    assert (exported_dir / "model.irpa").exists()


def test_torch_importer_copies_an_archive_in_the_output_directory(tmp_path: Path):
    exported = _export_with_archive(tmp_path / "weights.irpa")

    _, result = _import(exported, None, tmp_path)

    assert result.input_irpa == tmp_path / "weights_copy.irpa"
    assert _archive(result.input_irpa)


def test_torch_importer_copies_a_read_only_archive(tmp_path: Path):
    exported = _export_with_archive(tmp_path / "model.irpa")
    (tmp_path / "model.irpa").chmod(0o444)

    for _ in range(2):
        _, result = _import(exported, None, tmp_path / "imported")
        assert _archive(result.input_irpa)


def test_torch_importer_can_be_reused(tmp_path: Path):
    args = (torch.randn(3, 2),)
    importer = TorchImporter(output_dir=tmp_path, externalize_parameters=True)
    assert importer.import_model(M(), args).input_irpa is not None

    with import_decompositions():
        exported = export(Parameterless(), args=args)
    assert importer.import_model(exported).input_irpa is None


def test_torch_importer_leaves_the_archive_without_externalization(tmp_path: Path):
    exported = _export_with_archive(tmp_path / "model.irpa")

    importer, result = _import(exported, None, tmp_path / "imported", externalize=False)

    # The module refers to the archive of the caller, who loads it at runtime.
    assert result.input_irpa is None
    assert _named_parameters(_imported_asm(importer))
