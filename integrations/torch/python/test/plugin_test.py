# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for the compile driver plugin and the lazy exports it relies on."""

import importlib.metadata
import pkgutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch
from iree.compiler import driver
from iree.compiler.importer import get_importer_from_enum, registry
from iree.compiler.tools.model_tools.__main__ import app
from iree.core.plugins import create_plugin_manager
from iree.runtime import (
    Config,
    ParameterIndex,
    VmModule,
    create_io_parameters_module,
    load_vm_flatbuffer_file,
    load_vm_modules,
)
from typer.testing import CliRunner

import iree.importers.torch
from iree.importers.torch import (
    FxProgramsBuilder,
    export,
    import_decompositions,
    plugin,
)
from iree.importers.torch.plugin.importer import TorchImporter


def _run_python(code: str) -> None:
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True)


def _is_installed() -> bool:
    try:
        importlib.metadata.distribution("iree-importer-torch")
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


needs_wheel = pytest.mark.skipif(
    not _is_installed(), reason="needs the installed iree-importer-torch package"
)


@pytest.fixture
def pm():
    manager = create_plugin_manager(registry, "iree.compiler.plugins")
    if not manager.is_registered(plugin):
        manager.register(plugin)
    return manager


# Lazy exports


def test_import_does_not_load_torch():
    _run_python(
        """
        import sys
        import iree.importers.torch.plugin
        assert "torch" not in sys.modules
        from iree.importers.torch import export
        assert "torch" in sys.modules
        assert callable(export)
        """
    )


def test_exports():
    package = iree.importers.torch
    assert package._SUBMODULES.keys() == set(package.__all__)
    assert set(package.__all__) <= set(dir(package))
    for name in package.__all__:
        assert getattr(package, name) is not None
    with pytest.raises(AttributeError, match="has no attribute 'missing'"):
        package.missing


def test_submodules_are_attributes():
    _run_python(
        """
        import iree.importers.torch as package
        assert "params" in dir(package)
        assert package.params.ParameterArchive is package.ParameterArchive
        """
    )


def test_import_reports_why_a_submodule_fails():
    _run_python(
        """
        import torch.export
        del torch.export.ExportedProgram
        try:
            from iree.importers.torch import FxPrograms
        except ImportError as e:
            assert "ExportedProgram" in str(e), e
        else:
            raise AssertionError("expected an ImportError")
        """
    )


def test_first_access_from_several_threads():
    _run_python(
        """
        import threading
        from concurrent.futures import ThreadPoolExecutor
        import iree.importers.torch as package
        names = ["ExportContext", "FxPrograms", "export", "load_pt2"]
        barrier = threading.Barrier(len(names))
        def access(name):
            barrier.wait()
            return getattr(package, name)
        with ThreadPoolExecutor(len(names)) as executor:
            assert all(executor.map(access, names))
        """
    )


def test_no_export_is_named_like_a_submodule():
    """Importing a submodule sets it as an attribute of the package, which would
    hide a lazy export of the same name."""
    package = iree.importers.torch
    submodules = {module.name for module in pkgutil.iter_modules(package.__path__)}
    assert not submodules & set(package.__all__)


# Registration


def test_get_importer_from_enum(pm, tmp_path: Path):
    factory = get_importer_from_enum("torch", pm)
    importer = factory(output_dir=tmp_path, externalize_parameters=True)
    assert isinstance(importer, TorchImporter)
    assert importer.output_dir == tmp_path


@needs_wheel
def test_lookups_do_not_load_torch():
    _run_python(
        """
        import sys
        from iree.compiler.backends import BackendConfigRegistry
        from iree.compiler.importer import get_importer_from_enum
        get_importer_from_enum("torch")
        BackendConfigRegistry.get_path("host-cpu")
        assert "iree.importers.torch.plugin" in sys.modules
        assert "torch" not in sys.modules
        """
    )


# Compile driver


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64)

    def forward(self, x):
        return self.linear(x)

    def twice(self, x):
        return self.linear(x) * 2.0


def _run(vmfb: Path, *inputs: torch.Tensor, function: str = "main") -> np.ndarray:
    module = load_vm_flatbuffer_file(str(vmfb), driver="local-task")
    return module[function](*(x.numpy() for x in inputs)).to_host()


def _run_encoded(vmfb: Path, archive: Path, x: torch.Tensor) -> np.ndarray:
    index = ParameterIndex()
    index.load(str(archive))
    config = Config("local-task")
    *_, module = load_vm_modules(
        create_io_parameters_module(
            config.vm_instance, index.create_provider(scope="encoded")
        ),
        VmModule.mmap(config.vm_instance, str(vmfb)),
        config=config,
    )
    return module["main"](x.numpy()).to_host()


def _build(model: Linear, x: torch.Tensor) -> FxProgramsBuilder:
    builder = FxProgramsBuilder(model)
    with import_decompositions():
        builder.export_program(Linear.forward, name="main", args=(x,))
        builder.export_program(Linear.twice, name="twice", args=(x,))
    return builder


def _save(model: Linear, x: torch.Tensor, directory: Path) -> Path:
    path = directory / "model.pt2"
    torch.export.save(torch.export.export(model, (x,)), path)
    return path


def _export(model: Linear, x: torch.Tensor, **kwargs):
    with import_decompositions():
        return export(model, args=(x,), **kwargs)


@pytest.mark.parametrize(
    "kind", ["module", "exported_program", "pt2", "fx_programs", "export_output"]
)
def test_compile(pm, tmp_path: Path, kind: str):
    model, x = Linear().eval(), torch.randn(2, 64)
    example_args = (x,) if kind == "module" else None
    source = {
        "module": lambda: model,
        "exported_program": lambda: torch.export.export(model, (x,)),
        "pt2": lambda: _save(model, x, tmp_path),
        "fx_programs": lambda: _build(model, x),
        "export_output": lambda: _export(model, x),
    }[kind]()

    result = driver.compile(
        source, example_args, framework="torch", output_dir=tmp_path / "out", pm=pm
    )

    expected = model(x).detach().numpy()
    np.testing.assert_allclose(_run(result.vmfb, x), expected, rtol=1e-4, atol=1e-5)
    if kind == "fx_programs":
        np.testing.assert_allclose(
            _run(result.vmfb, x, function="twice"), 2 * expected, rtol=1e-4, atol=1e-5
        )


def test_compile_dynamic_shapes(pm, tmp_path: Path):
    model = Linear().eval()
    result = driver.compile(
        model,
        (torch.randn(2, 64),),
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},
        framework="torch",
        output_dir=tmp_path,
        pm=pm,
    )

    x = torch.randn(5, 64)
    np.testing.assert_allclose(
        _run(result.vmfb, x), model(x).detach().numpy(), rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("kind", ["module", "export_output"])
def test_compile_with_parameter_encoding(
    pm, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
):
    monkeypatch.chdir(tmp_path)
    model, x = Linear().eval(), torch.randn(2, 64)
    source = (
        model if kind == "module" else _export(model, x, parameter_archive="model.irpa")
    )

    result = driver.compile(
        source,
        (x,),
        framework="torch",
        enable_parameter_encoding=True,
        output_dir=tmp_path / "out",
        pm=pm,
    )

    assert result.encoded_irpa is not None
    np.testing.assert_allclose(
        _run_encoded(result.vmfb, result.encoded_irpa, x),
        model(x).detach().numpy(),
        rtol=1e-4,
        atol=1e-5,
    )
    # The driver consumes the archive of the import, not the one of the caller.
    assert (tmp_path / "model.irpa").exists() == (kind == "export_output")


def test_compile_keeps_an_archive_in_the_workdir(pm, tmp_path: Path):
    x = torch.randn(2, 64)
    archive = tmp_path / "work" / "weights.irpa"
    exported = _export(Linear().eval(), x, parameter_archive=archive)
    contents = archive.read_bytes()

    for name in ("first", "second"):
        result = driver.compile(
            exported,
            framework="torch",
            enable_parameter_encoding=True,
            output_dir=tmp_path / name,
            workdir=archive.parent,
            pm=pm,
        )
        assert result.encoded_irpa is not None
        assert archive.read_bytes() == contents


@needs_wheel
def test_model_tool_compiles_pt2_file(tmp_path: Path):
    model, x = Linear().eval(), torch.randn(2, 64)
    path = _save(model, x, tmp_path)

    for arguments in (
        ["import", str(path), str(tmp_path / "imported")],
        ["compile", str(tmp_path / "imported"), str(tmp_path / "from_import")],
        ["compile", str(path), str(tmp_path / "direct")],
    ):
        result = CliRunner().invoke(app, arguments, catch_exceptions=False)
        assert result.exit_code == 0, result.output

    expected = model(x).detach().numpy()
    for directory in ("from_import", "direct"):
        output = _run(tmp_path / directory / "model.vmfb", x)
        np.testing.assert_allclose(output, expected, rtol=1e-4, atol=1e-5)
