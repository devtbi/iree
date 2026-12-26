// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// HAL plugin for dynamic_test.py. It counts what the host does with it, and the
// environment variable FIXTURE_BEHAVIOR selects how it misbehaves. It is built
// with the runtime headers only and uses the runtime of the host.

#include <stdlib.h>
#include <string.h>

#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/dynamic/api.h"
#include "iree/hal/local/executable_plugin.h"

IREE_FLAG(int32_t, fixture_value, 17, "External HAL lifecycle fixture flag.");
static int registrations, driver_creates, driver_destroys;
static int device_creates, device_destroys, executable_loads,
    executable_unloads;

__attribute__((constructor)) static void initialize_fixture(void) {
  const char* behavior = getenv("FIXTURE_BEHAVIOR");
  if (behavior && strcmp(behavior, "constructor") == 0) {
    iree_status_free(
        iree_hal_register_dynamic_drivers(iree_hal_driver_registry_default()));
  }
}

typedef struct fixture_object_t {
  iree_hal_resource_t resource;
  iree_allocator_t allocator;
} fixture_object_t;

static void device_destroy(iree_hal_device_t* device) {
  ++device_destroys;
  fixture_object_t* object = (fixture_object_t*)device;
  iree_allocator_free(object->allocator, object);
}
static iree_string_view_t device_id(iree_hal_device_t* device) {
  return IREE_SV("fixture");
}
static const iree_hal_device_vtable_t device_vtable = {
    .destroy = device_destroy, .id = device_id};

static void driver_destroy(iree_hal_driver_t* driver) {
  ++driver_destroys;
  fixture_object_t* object = (fixture_object_t*)driver;
  iree_allocator_free(object->allocator, object);
}
static iree_status_t query_devices(iree_hal_driver_t* driver,
                                   iree_allocator_t allocator,
                                   iree_host_size_t* count,
                                   iree_hal_device_info_t** infos) {
  *count = 1;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(**infos), (void**)infos));
  (*infos)->device_id = 0;
  return iree_ok_status();
}
static iree_status_t create_device(
    iree_hal_driver_t* driver, iree_hal_device_id_t id,
    iree_host_size_t param_count, const iree_string_pair_t* params,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t allocator, iree_hal_device_t** out_device) {
  fixture_object_t* object = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*object), (void**)&object));
  object->allocator = allocator;
  iree_hal_resource_initialize(&device_vtable, &object->resource);
  *out_device = (iree_hal_device_t*)object;
  ++device_creates;
  return iree_ok_status();
}
static const iree_hal_driver_vtable_t driver_vtable = {
    .destroy = driver_destroy,
    .query_available_devices = query_devices,
    .create_device_by_id = create_device};

static iree_status_t enumerate(void* self, iree_host_size_t* count,
                               const iree_hal_driver_info_t** infos) {
  static const iree_hal_driver_info_t info = {
      .driver_name = IREE_SVL("fixture"),
      .full_name = IREE_SVL("Lifecycle fixture")};
  *count = 1;
  *infos = &info;
  return iree_ok_status();
}
static iree_status_t create_driver(void* self, iree_string_view_t name,
                                   iree_allocator_t allocator,
                                   iree_hal_driver_t** out_driver) {
  fixture_object_t* object = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*object), (void**)&object));
  object->allocator = allocator;
  iree_hal_resource_initialize(&driver_vtable, &object->resource);
  *out_driver = (iree_hal_driver_t*)object;
  ++driver_creates;
  return iree_ok_status();
}
static const iree_hal_driver_factory_t factory = {.enumerate = enumerate,
                                                  .try_create = create_driver};

IREE_API_EXPORT iree_status_t
iree_hal_fixture_driver_module_register(iree_hal_driver_registry_t* registry) {
  ++registrations;
  const char* behavior = getenv("FIXTURE_BEHAVIOR");
  if (behavior && strcmp(behavior, "recursive") == 0) {
    return iree_hal_register_dynamic_drivers(registry);
  }
  IREE_RETURN_IF_ERROR(
      iree_hal_driver_registry_register_factory(registry, &factory));
  if (behavior && strcmp(behavior, "fail") == 0) {
    return iree_make_status(IREE_STATUS_ABORTED,
                            "deliberate registration failure");
  }
  return iree_ok_status();
}
IREE_API_EXPORT iree_status_t
iree_hal_alias_driver_module_register(iree_hal_driver_registry_t* registry) {
  ++registrations;
  return iree_ok_status();
}
IREE_API_EXPORT iree_status_t iree_hal_collision_driver_module_register(
    iree_hal_driver_registry_t* registry) {
  static const iree_hal_driver_factory_t collision = {
      .enumerate = enumerate, .try_create = create_driver};
  ++registrations;
  return iree_hal_driver_registry_register_factory(registry, &collision);
}
IREE_API_EXPORT void* fixture_registry(void) {
  return iree_hal_driver_registry_default();
}
IREE_API_EXPORT int fixture_count(int which) {
  const int counts[] = {registrations,    driver_creates,    driver_destroys,
                        device_creates,   device_destroys,   FLAG_fixture_value,
                        executable_loads, executable_unloads};
  return counts[which];
}

static iree_hal_executable_plugin_status_t executable_load(
    const iree_hal_executable_plugin_environment_v0_t* environment,
    size_t count, const iree_hal_executable_plugin_string_pair_t* params,
    void** self) {
  *self = NULL;
  ++executable_loads;
  return 0;
}
static void executable_unload(void* self) { ++executable_unloads; }
IREE_HAL_EXECUTABLE_PLUGIN_EXPORT const iree_hal_executable_plugin_header_t**
iree_hal_executable_plugin_query(iree_hal_executable_plugin_version_t version,
                                 void* reserved) {
  static const iree_hal_executable_plugin_header_t header = {
      .version = IREE_HAL_EXECUTABLE_PLUGIN_VERSION_LATEST,
      .name = "fixture_executable",
      .sanitizer = IREE_HAL_EXECUTABLE_PLUGIN_SANITIZER_KIND};
  static const iree_hal_executable_plugin_v0_t plugin = {
      .header = &header, .load = executable_load, .unload = executable_unload};
  return (const iree_hal_executable_plugin_header_t**)&plugin;
}
