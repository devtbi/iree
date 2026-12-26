# HAL plugins (experimental)

A HAL plugin is a shared library with one or more HAL drivers that is loaded at
runtime, so a driver can be shipped separately from IREE. Plugins are supported
on Linux, Android and macOS.

## Loading plugins

Name the plugins in the environment variable `IREE_DYNAMIC_HAL`:

```shell
export IREE_DYNAMIC_HAL=<id>=<path>[,<id>=<path>...]
```

The host reads the variable once and never unloads a plugin. Invalid entries,
different paths for the same ID, libraries that cannot be loaded and drivers
whose names are already taken are errors. If one plugin fails, the host adds the
drivers of none.

The IREE tools that use devices and the Python package `iree.runtime` load
plugins on startup. Other applications load them by calling
`iree_hal_register_dynamic_drivers` from [`api.h`](api.h) after it registered
its built-in drivers and before it parses flags.

## Building a host

The host must export the symbols of the runtime. With CMake, configure with
`-DIREE_EXPERIMENTAL_RUNTIME_DYNAMIC_PLUGINS=ON` and set the property
`ENABLE_EXPORTS` on executables. With Bazel, link executables with
`-Wl,--export-dynamic` (`-Wl,-export_dynamic` on macOS). The `iree-base-runtime`
Python packages for Linux are built this way.

The runtime must be part of a single library or executable, and no other runtime
in the process may export its symbols.

## Building a plugin

A plugin exports a registration function. `<id>` is the name used in
`IREE_DYNAMIC_HAL`, which must be a C identifier:

```c
IREE_API_EXPORT __attribute__((visibility("default"))) iree_status_t
iree_hal_<id>_driver_module_register(iree_hal_driver_registry_t* registry);
```

The function registers driver factories, as the built-in drivers do. It must not
create devices or read flags, which are parsed later. Initializing the drivers of
the host again is an error. The plugin can define its own flags with `IREE_FLAG`.

* Use the headers of the runtime, but do not link its libraries. A plugin with
  its own copy would not share flags and other global state with the host.
* Allow undefined symbols, which the linkers of macOS
  (`-Wl,-undefined,dynamic_lookup`) and the Android NDK (`-Wl,-z,undefs`) reject
  by default.
* Use the IREE revision and the build settings of the host. There is no stable
  ABI and no check for mismatches.
* Runtime libraries that the host does not use are not part of it, and CMake
  builds do not export the symbols of flatcc. Link those into the plugin.

[`test/plugin.c`](test/plugin.c) is a small example.

## Shipping a plugin in a Python package

A Python package can declare its plugins with an entry point, so that users do
not have to set `IREE_DYNAMIC_HAL`:

```toml
[project.entry-points."iree.runtime.hal_plugins"]
my_driver = "my_package._hal_plugins:hal_plugins"
```

The entry point is a function without arguments that returns pairs of plugin ID
and library path:

```python
def hal_plugins():
    return [("my_driver", Path(__file__).parent / "libmy_driver.so")]
```

It runs before `iree.runtime` is loaded, so neither the function nor the modules
that are imported for it, such as `my_package/__init__.py`, may import
`iree.runtime`. Put it into a module of its own. It then also works if
`my_package` is the first to import `iree.runtime`.

`iree.runtime` and the tools in its package add these plugins to
`IREE_DYNAMIC_HAL` on startup. To use another build of an installed plugin,
uninstall its package, as different paths for the same ID are an error. An entry
point that fails is an error, too.
