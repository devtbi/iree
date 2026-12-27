# IREE Python Runtime Components

This package provides an API for running compiled IREE binaries and interfacing with the hardware-abstraction-layer.

## Run a compiled model

`iree.runtime.model_loading` loads what `iree.compiler.driver.compile` returns:
the `CompileResult`, the path of its `metadata.json`, or only the compiled module.

```python
from pathlib import Path

import numpy as np

from iree.runtime.model_loading import create_model_runtime

runtime = create_model_runtime(Path("compiled/metadata.json"))
main = runtime.get_function_by_name("main")
result = main(np.ones(4, dtype=np.float32))
print(result.numpy())
```

The devices and the encoded parameters come from the compile result. Functions take
NumPy arrays, PyTorch tensors, `DeviceTensor`s and the tensors of other libraries that
support DLPack. They return `DeviceTensor`s.

### PyTorch

`DeviceTensor.torch()` returns the contents as a PyTorch tensor:

```python
result = main(torch.ones(4)).torch()
```

The extra `iree-base-runtime[torch]` installs PyTorch. The runtime does not import it
before the first conversion.

### Copies

Arguments are imported through DLPack and share the memory of the tensor. They are copied
if the tensor is not contiguous, if its memory is not aligned to
`iree.runtime.HEAP_BUFFER_ALIGNMENT`, if it is a conjugated or negated view, or if the
model runs on another device than the CPU.

`DeviceTensor.numpy()` and `DeviceTensor.torch()` share the memory of the result if
`DeviceTensor.is_mappable()` returns True, as on CPU devices. Otherwise, they return a
copy in host memory.

## Plugins

A package can add device drivers and tensor types. It declares its plugin module in its
`pyproject.toml`:

```toml
[project.entry-points."iree.runtime.plugins"]
example = "example_package.plugin"
```

The module implements one or both of these hooks:

```python
import sys

from iree.core.plugins import hookimpl


@hookimpl
def register_runtime_drivers():
    from iree.runtime.drivers import DLDeviceType, DriverData

    return [DriverData(driver_id="example", dlpack_type=DLDeviceType.NONE)]


@hookimpl
def add_tensor_importer():
    # Nobody can pass such a tensor before the framework is imported.
    framework = sys.modules.get("example_framework")
    if framework is None:
        return {}
    from .tensor import import_tensor

    return {framework.Tensor: import_tensor}
```

`register_runtime_drivers` describes the devices of a HAL driver that the runtime already
has. `add_tensor_importer` is for types that support DLPack but need more than that, see
`iree.runtime.tensor_utils.TensorImporter`. It is called for each import, so it must not
import a framework itself. A plugin module that uses the runtime at its top level has to do
so after its hooks.
