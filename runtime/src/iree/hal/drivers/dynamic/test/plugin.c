// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// HAL plugin for the tests of the tools and Python bindings that wraps the
// local-sync driver of the host. It is built with the runtime headers only and
// uses the runtime of the host.

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/local_sync/sync_driver.h"
#include "iree/tooling/device_util.h"

#if defined(TEST_PLUGIN_MISSING_DEPENDENCY)
void iree_hal_test_plugin_missing_dependency(void);
#endif  // TEST_PLUGIN_MISSING_DEPENDENCY

IREE_FLAG(int32_t, test_plugin_value, 0,
          "Must be 31 to create the test-plugin driver.");

static iree_status_t test_plugin_factory_enumerate(
    void* self, iree_host_size_t* out_driver_info_count,
    const iree_hal_driver_info_t** out_driver_infos) {
  static const iree_hal_driver_info_t driver_infos[1] = {{
      .driver_name = IREE_SVL("test-plugin"),
      .full_name = IREE_SVL("local-sync driver of a HAL plugin"),
  }};
  *out_driver_info_count = IREE_ARRAYSIZE(driver_infos);
  *out_driver_infos = driver_infos;
  return iree_ok_status();
}

static iree_status_t test_plugin_factory_try_create(
    void* self, iree_string_view_t driver_name, iree_allocator_t host_allocator,
    iree_hal_driver_t** out_driver) {
  if (FLAG_test_plugin_value != 31) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "--test_plugin_value=31 not parsed");
  }
  iree_hal_sync_device_params_t params;
  iree_hal_sync_device_params_initialize(&params);
  iree_hal_allocator_t* device_allocator = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_allocator_create_heap(
      driver_name, host_allocator, host_allocator, &device_allocator));
  iree_status_t status = iree_hal_sync_driver_create(
      driver_name, &params, /*loader_count=*/0, /*loaders=*/NULL,
      device_allocator, host_allocator, out_driver);
  iree_hal_allocator_release(device_allocator);
  return status;
}

static int registration_count = 0;

IREE_API_EXPORT int iree_hal_test_plugin_registration_count(void) {
  return registration_count;
}

IREE_API_EXPORT iree_status_t iree_hal_test_plugin_driver_module_register(
    iree_hal_driver_registry_t* registry) {
  ++registration_count;
#if defined(TEST_PLUGIN_MISSING_DEPENDENCY)
  iree_hal_test_plugin_missing_dependency();
#endif  // TEST_PLUGIN_MISSING_DEPENDENCY
  static const iree_hal_driver_factory_t factory = {
      .self = NULL,
      .enumerate = test_plugin_factory_enumerate,
      .try_create = test_plugin_factory_try_create,
  };
  return iree_hal_driver_registry_register_factory(registry, &factory);
}

IREE_API_EXPORT iree_status_t iree_hal_test_failure_driver_module_register(
    iree_hal_driver_registry_t* registry) {
  return iree_make_status(IREE_STATUS_ABORTED, "test registration failure");
}

// Starts the registration that it is part of again.
IREE_API_EXPORT iree_status_t iree_hal_test_recursion_driver_module_register(
    iree_hal_driver_registry_t* registry) {
  return iree_hal_initialize_available_drivers();
}
