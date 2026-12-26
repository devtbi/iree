// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Must define _GNU_SOURCE before includes to get Dl_info/dladdr from dlfcn.h.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif  // _GNU_SOURCE

#include <stdlib.h>
#include <string.h>

#include "iree/base/threading/call_once.h"
#include "iree/base/threading/mutex.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/drivers/dynamic/api.h"

#if defined(IREE_PLATFORM_APPLE) || defined(IREE_PLATFORM_LINUX) || \
    defined(IREE_PLATFORM_ANDROID)

#include <dlfcn.h>
#include <stdio.h>
#include <sys/stat.h>

typedef iree_status_t (*iree_hal_dynamic_register_fn_t)(
    iree_hal_driver_registry_t* registry);

typedef struct iree_hal_dynamic_request_t {
  char* id;
  char* path;
  void* image;
  iree_hal_dynamic_register_fn_t register_fn;
  bool duplicate;
} iree_hal_dynamic_request_t;

typedef struct iree_hal_dynamic_image_t {
  void* handle;
  struct iree_hal_dynamic_image_t* next;
} iree_hal_dynamic_image_t;

static iree_once_flag iree_hal_dynamic_once = IREE_ONCE_FLAG_INIT;
static iree_slim_mutex_t iree_hal_dynamic_mutex;
static bool iree_hal_dynamic_initialized;
static iree_status_t iree_hal_dynamic_error;
static iree_hal_driver_registry_t* iree_hal_dynamic_factories;
static iree_hal_dynamic_image_t* iree_hal_dynamic_images;
static _Thread_local bool iree_hal_dynamic_in_call;
static _Thread_local bool iree_hal_dynamic_recursed;

static void iree_hal_dynamic_initialize_mutex(void) {
  iree_slim_mutex_initialize(&iree_hal_dynamic_mutex);
}

static bool iree_hal_dynamic_valid_id(const char* id) {
  for (iree_host_size_t i = 0; id[i]; ++i) {
    char c = id[i];
    if (c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (i && c >= '0' && c <= '9')) {
      continue;
    }
    return false;
  }
  return id[0] != 0;
}

// Returns the last error of the dynamic linker, which may have none to report,
// such as when RTLD_NOLOAD finds no loaded library.
static const char* iree_hal_dynamic_last_error(void) {
  const char* error = dlerror();
  return error ? error : "not loaded as a library";
}

static iree_status_t iree_hal_dynamic_open(const char* path, int flags,
                                           void** out_image) {
  iree_hal_dynamic_image_t* image = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(iree_allocator_system(),
                                             sizeof(*image), (void**)&image));
  image->handle = dlopen(path, flags);
  if (!image->handle) {
    iree_allocator_free(iree_allocator_system(), image);
    return iree_make_status(IREE_STATUS_UNAVAILABLE, "opening '%s': %s", path,
                            iree_hal_dynamic_last_error());
  }
  // Constructors may already have published pointers in the flag registry.
  image->next = iree_hal_dynamic_images;
  iree_hal_dynamic_images = image;
  *out_image = image->handle;
  return iree_ok_status();
}

static iree_status_t iree_hal_dynamic_verify_owner_scope(void* global_scope) {
  void* registry = (void*)&iree_hal_driver_registry_default;
  void* flags = (void*)&iree_flags_parse;
  Dl_info owner, flag_owner, loader_owner;
  if (!dladdr(registry, &owner) || !dladdr(flags, &flag_owner) ||
      !dladdr((void*)&iree_hal_dynamic_verify_owner_scope, &loader_owner) ||
      owner.dli_fbase != flag_owner.dli_fbase ||
      owner.dli_fbase != loader_owner.dli_fbase) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "HAL, flag and loader symbols must have one runtime owner");
  }
  void* global_registry =
      dlsym(global_scope, "iree_hal_driver_registry_default");
  void* global_flags = dlsym(global_scope, "iree_flags_parse");
  if ((global_registry && global_registry != registry) ||
      (global_flags && global_flags != flags)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "another runtime owns global HAL or flag symbols");
  }
  if (global_registry == registry && global_flags == flags) {
    return iree_ok_status();
  }
  // The runtime may be in a library opened with RTLD_LOCAL, such as a Python
  // extension module. Opening it again makes its symbols global.
  void* image = NULL;
  iree_status_t status = iree_hal_dynamic_open(
      owner.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_GLOBAL, &image);
  if (iree_status_is_ok(status) &&
      (dlsym(global_scope, "iree_hal_driver_registry_default") != registry ||
       dlsym(global_scope, "iree_flags_parse") != flags)) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "host runtime symbols are not globally visible");
  }
  return iree_status_annotate(
      status,
      IREE_SV("HAL plugins need a host that exports the IREE runtime; CMake "
              "builds require -DIREE_EXPERIMENTAL_RUNTIME_DYNAMIC_PLUGINS=ON "
              "and the property ENABLE_EXPORTS on executables"));
}

static iree_status_t iree_hal_dynamic_verify_owner(void) {
  // RTLD_DEFAULT can see the calling RTLD_LOCAL image on ELF. Query the
  // main program's scope to check what a separately loaded plugin will see.
  void* global_scope = dlopen(NULL, RTLD_NOW);
  if (!global_scope) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "opening process symbol scope: %s",
                            iree_hal_dynamic_last_error());
  }
  iree_status_t status = iree_hal_dynamic_verify_owner_scope(global_scope);
  dlclose(global_scope);
  return status;
}

static iree_status_t iree_hal_dynamic_resolve(
    iree_hal_dynamic_request_t* request) {
  iree_host_size_t length =
      strlen(request->id) + sizeof("iree_hal__driver_module_register");
  char* symbol = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(iree_allocator_system(), length, (void**)&symbol));
  snprintf(symbol, length, "iree_hal_%s_driver_module_register", request->id);
  dlerror();
  void* address = dlsym(request->image, symbol);
  const char* error = dlerror();
  iree_status_t status = iree_ok_status();
  if (error || !address) {
    status =
        iree_make_status(IREE_STATUS_NOT_FOUND, "symbol '%s' in '%s': %s",
                         symbol, request->path, error ? error : "null symbol");
  } else {
    Dl_info owner;
    struct stat requested_stat, owner_stat;
    if (!dladdr(address, &owner) || stat(request->path, &requested_stat) ||
        stat(owner.dli_fname, &owner_stat) ||
        requested_stat.st_dev != owner_stat.st_dev ||
        requested_stat.st_ino != owner_stat.st_ino) {
      status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                "symbol '%s' is not owned by '%s'", symbol,
                                request->path);
    } else {
      request->register_fn = (iree_hal_dynamic_register_fn_t)address;
    }
  }
  iree_allocator_free(iree_allocator_system(), symbol);
  return status;
}

static iree_status_t iree_hal_dynamic_prepare_requests(
    char* snapshot, iree_host_size_t count,
    iree_hal_dynamic_request_t* requests) {
  char* entry = snapshot;
  // Validate the entire grammar before resolving paths or opening any image.
  for (iree_host_size_t i = 0; i < count; ++i) {
    char* next = strchr(entry, ',');
    if (next) *next++ = 0;
    char* path = strchr(entry, '=');
    if (!path) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "HAL request '%s' must be id=path", entry);
    }
    *path++ = 0;
    if (!iree_hal_dynamic_valid_id(entry) || !*path) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "invalid HAL id or empty path in '%s=%s'", entry,
                              path);
    }
    requests[i].id = entry;
    entry = next;
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    char* path = requests[i].id + strlen(requests[i].id) + 1;
    requests[i].path = realpath(path, NULL);
    if (!requests[i].path) {
      return iree_make_status(IREE_STATUS_NOT_FOUND,
                              "cannot resolve HAL '%s' path '%s'",
                              requests[i].id, path);
    }
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (strcmp(requests[i].id, requests[j].id)) continue;
      if (strcmp(requests[i].path, requests[j].path)) {
        return iree_make_status(
            IREE_STATUS_ALREADY_EXISTS,
            "HAL id '%s' has conflicting paths '%s' and '%s'", requests[i].id,
            requests[j].path, requests[i].path);
      }
      requests[i].duplicate = true;
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_dynamic_load(
    iree_host_size_t count, iree_hal_dynamic_request_t* requests,
    iree_hal_driver_registry_t* staging) {
  IREE_RETURN_IF_ERROR(iree_hal_dynamic_verify_owner());
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (requests[i].duplicate) continue;
    for (iree_host_size_t j = 0; j < i; ++j) {
      if (!strcmp(requests[i].path, requests[j].path)) {
        requests[i].image = requests[j].image;
        break;
      }
    }
    if (!requests[i].image) {
      IREE_RETURN_IF_ERROR(iree_hal_dynamic_open(
          requests[i].path, RTLD_NOW | RTLD_LOCAL, &requests[i].image));
    }
    if (iree_hal_dynamic_recursed) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "recursive HAL initialization from constructor");
    }
    IREE_RETURN_IF_ERROR(iree_hal_dynamic_resolve(&requests[i]));
  }
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (requests[i].duplicate) continue;
    iree_status_t status = requests[i].register_fn(staging);
    if (iree_status_is_ok(status) && iree_hal_dynamic_recursed) {
      status =
          iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                           "recursive HAL initialization from registration");
    }
    if (!iree_status_is_ok(status)) {
      return iree_status_annotate_f(status, "registering HAL '%s' from '%s'",
                                    requests[i].id, requests[i].path);
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_dynamic_initialize(void) {
  const char* environment = getenv("IREE_DYNAMIC_HAL");
  if (!environment || !environment[0]) return iree_ok_status();
  iree_allocator_t allocator = iree_allocator_system();
  char* snapshot = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(allocator, strlen(environment) + 1,
                                             (void**)&snapshot));
  strcpy(snapshot, environment);
  iree_host_size_t count = 1;
  for (char* c = snapshot; *c; ++c) count += *c == ',';
  iree_hal_dynamic_request_t* requests = NULL;
  iree_hal_driver_registry_t* staging = NULL;
  iree_hal_driver_registry_t* factories = NULL;
  iree_status_t status = iree_allocator_malloc_array(
      allocator, count, sizeof(*requests), (void**)&requests);
  if (iree_status_is_ok(status)) {
    status = iree_hal_dynamic_prepare_requests(snapshot, count, requests);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_driver_registry_allocate(allocator, &staging);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_dynamic_load(count, requests, staging);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_driver_registry_allocate(allocator, &factories);
  }
  if (iree_status_is_ok(status)) {
    status = iree_status_annotate(
        iree_hal_driver_registry_import(staging, factories),
        IREE_SV("collecting the drivers of the HAL plugins"));
  }
  if (iree_status_is_ok(status)) {
    iree_hal_dynamic_factories = factories;
  } else {
    iree_hal_driver_registry_free(factories);
  }
  iree_hal_driver_registry_free(staging);
  if (requests) {
    for (iree_host_size_t i = 0; i < count; ++i) free(requests[i].path);
  }
  iree_allocator_free(allocator, requests);
  iree_allocator_free(allocator, snapshot);
  return status;
}

IREE_API_EXPORT iree_status_t
iree_hal_register_dynamic_drivers(iree_hal_driver_registry_t* registry) {
  IREE_ASSERT_ARGUMENT(registry);
  if (iree_hal_dynamic_in_call) {
    iree_hal_dynamic_recursed = true;
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "recursive HAL initialization is unsupported");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_call_once(&iree_hal_dynamic_once, iree_hal_dynamic_initialize_mutex);
  iree_slim_mutex_lock(&iree_hal_dynamic_mutex);
  iree_hal_dynamic_in_call = true;
  if (!iree_hal_dynamic_initialized) {
    // Clones lose annotations, which name the plugin that failed.
    iree_hal_dynamic_error = iree_status_freeze(iree_hal_dynamic_initialize());
    iree_hal_dynamic_initialized = true;
  }
  iree_status_t status = iree_status_clone(iree_hal_dynamic_error);
  if (iree_status_is_ok(status) && iree_hal_dynamic_factories) {
    status = iree_status_annotate(
        iree_hal_driver_registry_import(iree_hal_dynamic_factories, registry),
        IREE_SV("adding the drivers of the HAL plugins"));
  }
  iree_hal_dynamic_in_call = false;
  iree_slim_mutex_unlock(&iree_hal_dynamic_mutex);
  IREE_TRACE_ZONE_END(z0);
  return status;
}

#else

IREE_API_EXPORT iree_status_t
iree_hal_register_dynamic_drivers(iree_hal_driver_registry_t* registry) {
  const char* environment = getenv("IREE_DYNAMIC_HAL");
  if (!environment || !environment[0]) return iree_ok_status();
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "dynamic HAL loading requires a POSIX host");
}

#endif  // IREE_PLATFORM_*
