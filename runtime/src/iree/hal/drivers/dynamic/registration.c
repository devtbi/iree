// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Must define _GNU_SOURCE before includes to get Dl_info/dladdr from dlfcn.h.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif  // _GNU_SOURCE

#include <stdlib.h>
#include <string.h>

#include "iree/base/threading/call_once.h"
#include "iree/hal/drivers/dynamic/api.h"

#if defined(IREE_PLATFORM_ANDROID) || defined(IREE_PLATFORM_APPLE) || \
    defined(IREE_PLATFORM_LINUX)

#include <ctype.h>
#include <dlfcn.h>
#include <stdio.h>

typedef iree_status_t (*iree_hal_dynamic_register_fn_t)(
    iree_hal_driver_registry_t* registry);

typedef struct iree_hal_dynamic_plugin_t {
  // Points into the copy of the environment variable.
  const char* id;
  // Canonical path allocated by realpath.
  char* path;
  iree_hal_dynamic_register_fn_t register_fn;
} iree_hal_dynamic_plugin_t;

// Loaded plugins, or the error that occurred when loading them. Initialized
// once and live for the lifetime of the process.
static iree_once_flag iree_hal_dynamic_once_flag = IREE_ONCE_FLAG_INIT;
static iree_status_t iree_hal_dynamic_status;
static iree_host_size_t iree_hal_dynamic_plugin_count;
static iree_hal_dynamic_plugin_t* iree_hal_dynamic_plugins;

// Makes the runtime symbols of the host visible to the plugins, which are
// linked without a runtime of their own.
static iree_status_t iree_hal_dynamic_expose_host_symbols(void) {
  // The address of a private function always belongs to the host. Those of
  // exported functions may resolve to another runtime in the process.
  Dl_info host_info;
  if (!dladdr((void*)&iree_hal_dynamic_expose_host_symbols, &host_info)) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "failed to find the library of the IREE runtime");
  }
  void* main_program = dlopen(NULL, RTLD_NOW);
  if (!main_program) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "failed to open the main program: %s", dlerror());
  }
  // Plugins resolve symbols in the scope of the main program. Any symbol of the
  // runtime works. RTLD_DEFAULT would also find those of a private library.
  const char* symbol_name = "iree_hal_driver_registry_default";
  void* visible_symbol = dlsym(main_program, symbol_name);
  if (!visible_symbol &&
      dlopen(host_info.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_GLOBAL)) {
    // The runtime is part of a library that was loaded with RTLD_LOCAL, such
    // as a Python extension module, and is global now.
    visible_symbol = dlsym(main_program, symbol_name);
  }
  dlclose(main_program);
  Dl_info visible_info;
  if (!visible_symbol || !dladdr(visible_symbol, &visible_info)) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "HAL plugins need a host that exports the IREE runtime; CMake builds "
        "require -DIREE_EXPERIMENTAL_RUNTIME_DYNAMIC_PLUGINS=ON and the "
        "property ENABLE_EXPORTS on executables");
  } else if (visible_info.dli_fbase != host_info.dli_fbase) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "HAL plugins would use the IREE runtime in '%s' "
                            "instead of the one in '%s' that loads them",
                            visible_info.dli_fname, host_info.dli_fname);
  }
  return iree_ok_status();
}

// Parses |entry| of the form `<id>=<path>` in place.
static iree_status_t iree_hal_dynamic_parse_plugin(
    char* entry, iree_hal_dynamic_plugin_t* out_plugin) {
  char* separator = strchr(entry, '=');
  bool is_valid = separator && separator != entry && separator[1];
  for (const char* c = entry; is_valid && c != separator; ++c) {
    is_valid = isalnum((unsigned char)*c) || *c == '_';
  }
  if (!is_valid) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid HAL plugin '%s'; expected <id>=<path> "
                            "where <id> is part of a C identifier",
                            entry);
  }
  *separator = 0;
  out_plugin->id = entry;
  out_plugin->path = realpath(separator + 1, /*resolved_path=*/NULL);
  if (!out_plugin->path) {
    return iree_make_status(IREE_STATUS_NOT_FOUND,
                            "HAL plugin '%s' not found at '%s'", entry,
                            separator + 1);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_dynamic_load_plugin(
    iree_hal_dynamic_plugin_t* plugin) {
  // Never closed as the library may have registered flags when it was loaded.
  void* library = dlopen(plugin->path, RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "failed to load HAL plugin '%s': %s", plugin->id,
                            dlerror());
  }
  char symbol_name[256];
  const int symbol_length =
      snprintf(symbol_name, sizeof(symbol_name),
               "iree_hal_%s_driver_module_register", plugin->id);
  if (symbol_length < (int)sizeof(symbol_name)) {
    plugin->register_fn =
        (iree_hal_dynamic_register_fn_t)dlsym(library, symbol_name);
  }
  if (!plugin->register_fn) {
    return iree_make_status(
        IREE_STATUS_NOT_FOUND,
        "HAL plugin '%s' does not export iree_hal_%s_driver_module_register",
        plugin->path, plugin->id);
  }
  return iree_ok_status();
}

// Parses all |entries| before loading the first library. |plugins| has a slot
// for every entry.
static iree_status_t iree_hal_dynamic_load_plugins(
    char* entries, iree_hal_dynamic_plugin_t* plugins,
    iree_host_size_t* out_plugin_count) {
  iree_host_size_t plugin_count = 0;
  for (char* entry = entries; entry;) {
    char* next_entry = strchr(entry, ',');
    if (next_entry) *next_entry++ = 0;
    iree_hal_dynamic_plugin_t* plugin = &plugins[plugin_count++];
    *out_plugin_count = plugin_count;
    IREE_RETURN_IF_ERROR(iree_hal_dynamic_parse_plugin(entry, plugin));
    for (iree_host_size_t i = 0; i + 1 < plugin_count; ++i) {
      if (strcmp(plugins[i].id, plugin->id) != 0) continue;
      if (strcmp(plugins[i].path, plugin->path) != 0) {
        return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                                "HAL plugin '%s' has two paths: '%s' and '%s'",
                                plugin->id, plugins[i].path, plugin->path);
      }
      // Ignore the repeated entry.
      free(plugin->path);
      memset(plugin, 0, sizeof(*plugin));
      *out_plugin_count = --plugin_count;
      break;
    }
    entry = next_entry;
  }
  IREE_RETURN_IF_ERROR(iree_hal_dynamic_expose_host_symbols());
  for (iree_host_size_t i = 0; i < plugin_count; ++i) {
    IREE_RETURN_IF_ERROR(iree_hal_dynamic_load_plugin(&plugins[i]));
  }
  return iree_ok_status();
}

static void iree_hal_dynamic_initialize(void) {
  const char* environment = getenv("IREE_DYNAMIC_HAL");
  if (!environment || !environment[0]) return;
  IREE_TRACE_ZONE_BEGIN(z0);

  iree_host_size_t entry_count = 1;
  for (const char* c = environment; *c; ++c) entry_count += *c == ',';

  // The plugins are followed by a copy of the environment variable.
  iree_allocator_t host_allocator = iree_allocator_system();
  const iree_host_size_t plugins_size =
      entry_count * sizeof(iree_hal_dynamic_plugin_t);
  const iree_host_size_t environment_size = strlen(environment) + 1;
  iree_hal_dynamic_plugin_t* plugins = NULL;
  iree_status_t status = iree_allocator_malloc(
      host_allocator, plugins_size + environment_size, (void**)&plugins);
  iree_host_size_t plugin_count = 0;
  if (iree_status_is_ok(status)) {
    char* entries = (char*)plugins + plugins_size;
    memcpy(entries, environment, environment_size);
    status = iree_hal_dynamic_load_plugins(entries, plugins, &plugin_count);
  }

  if (iree_status_is_ok(status)) {
    iree_hal_dynamic_plugins = plugins;
    iree_hal_dynamic_plugin_count = plugin_count;
  } else {
    for (iree_host_size_t i = 0; i < plugin_count; ++i) free(plugins[i].path);
    iree_allocator_free(host_allocator, plugins);
    iree_hal_dynamic_status = status;
  }
  IREE_TRACE_ZONE_END(z0);
}

// Fails if two drivers in |registry| have the same name. The registry itself
// would prefer the one registered last.
static iree_status_t iree_hal_dynamic_verify_driver_names(
    iree_hal_driver_registry_t* registry) {
  iree_allocator_t host_allocator = iree_allocator_system();
  iree_host_size_t info_count = 0;
  iree_hal_driver_info_t* infos = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_driver_registry_enumerate(
      registry, host_allocator, &info_count, &infos));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < info_count && iree_status_is_ok(status);
       ++i) {
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (!iree_string_view_equal(infos[i].driver_name, infos[j].driver_name)) {
        continue;
      }
      status = iree_make_status(
          IREE_STATUS_ALREADY_EXISTS, "driver '%.*s' already exists",
          (int)infos[i].driver_name.size, infos[i].driver_name.data);
      break;
    }
  }
  iree_allocator_free(host_allocator, infos);
  return status;
}

IREE_API_EXPORT iree_status_t
iree_hal_register_dynamic_drivers(iree_hal_driver_registry_t* registry) {
  IREE_ASSERT_ARGUMENT(registry);
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_call_once(&iree_hal_dynamic_once_flag, iree_hal_dynamic_initialize);
  iree_status_t status = iree_status_clone(iree_hal_dynamic_status);
  for (iree_host_size_t i = 0;
       i < iree_hal_dynamic_plugin_count && iree_status_is_ok(status); ++i) {
    const iree_hal_dynamic_plugin_t* plugin = &iree_hal_dynamic_plugins[i];
    status = plugin->register_fn(registry);
    if (iree_status_is_ok(status)) {
      status = iree_hal_dynamic_verify_driver_names(registry);
    }
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(status, "registering HAL plugin '%s=%s'",
                                      plugin->id, plugin->path);
    }
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

#else

IREE_API_EXPORT iree_status_t
iree_hal_register_dynamic_drivers(iree_hal_driver_registry_t* registry) {
  const char* environment = getenv("IREE_DYNAMIC_HAL");
  if (!environment || !environment[0]) return iree_ok_status();
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "HAL plugins are not supported on this platform");
}

#endif  // IREE_PLATFORM_*
