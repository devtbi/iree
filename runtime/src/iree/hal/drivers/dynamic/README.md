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
libraries that cannot be loaded and drivers whose names are already taken are
errors.

The IREE tools that use devices and the Python package `iree.runtime` load
plugins on startup. Other applications load them by calling
`iree_hal_register_dynamic_drivers` from [`api.h`](api.h) after it registered
its built-in drivers and before it parses flags.

## Building a host

The host must export the symbols of the runtime. With CMake, configure with
`-DIREE_EXPERIMENTAL_RUNTIME_DYNAMIC_PLUGINS=ON` and set the property
`ENABLE_EXPORTS` on executables. With Bazel, link executables with
`-Wl,--export-dynamic` (`-Wl,-export_dynamic` on macOS).

The runtime must be part of a single library or executable, and no other runtime
in the process may export its symbols.

## Building a plugin

A plugin exports a registration function. `<id>` is the name used in
`IREE_DYNAMIC_HAL`:

```c
IREE_API_EXPORT __attribute__((visibility("default"))) iree_status_t
iree_hal_<id>_driver_module_register(iree_hal_driver_registry_t* registry);
```

The function registers driver factories, as the built-in drivers do. It must not
initialize the drivers of the host again, create devices or read flags, which are
parsed later. The plugin can define its own flags with `IREE_FLAG`.

* Use the headers of the runtime, but do not link its libraries. A plugin with
  its own copy would not share flags and other global state with the host.
* Allow undefined symbols, which the linkers of macOS
  (`-Wl,-undefined,dynamic_lookup`) and the Android NDK (`-Wl,-z,undefs`) reject
  by default.
* Use the IREE revision and the build settings of the host. There is no stable
  ABI and no check for mismatches.
* Runtime libraries that the host does not use are not part of it, and CMake
  builds do not export third-party libraries such as flatcc. Link those into the
  plugin.

[`test/plugin.c`](test/plugin.c) is a small example.
