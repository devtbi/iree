// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Program for dynamic_test.py that hosts HAL plugins. Prints the names of all
// registered drivers and creates a device with the driver given by --driver.

#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "iree/async/util/proactor_pool.h"
#include "iree/base/api.h"
#include "iree/base/threading/numa.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/dynamic/api.h"
#include "iree/hal/drivers/local_sync/registration/driver_module.h"

IREE_FLAG(string, driver, "local-sync", "Driver to create a device with.");

static iree_status_t AllocateRegistry(
    iree_hal_driver_registry_t** out_registry) {
  IREE_RETURN_IF_ERROR(
      iree_hal_driver_registry_allocate(iree_allocator_system(), out_registry));
  IREE_RETURN_IF_ERROR(
      iree_hal_local_sync_driver_module_register(*out_registry));
  return iree_hal_register_dynamic_drivers(*out_registry);
}

static iree_status_t PrintDrivers(iree_hal_driver_registry_t* registry) {
  iree_host_size_t info_count = 0;
  iree_hal_driver_info_t* infos = nullptr;
  IREE_RETURN_IF_ERROR(iree_hal_driver_registry_enumerate(
      registry, iree_allocator_system(), &info_count, &infos));
  for (iree_host_size_t i = 0; i < info_count; ++i) {
    printf("%.*s\n", static_cast<int>(infos[i].driver_name.size),
           infos[i].driver_name.data);
  }
  iree_allocator_free(iree_allocator_system(), infos);
  return iree_ok_status();
}

static iree_status_t CreateDevice(iree_hal_driver_t* driver) {
  iree_hal_device_create_params_t params =
      iree_hal_device_create_params_default();
  IREE_RETURN_IF_ERROR(iree_async_proactor_pool_create(
      iree_numa_node_count(), /*node_ids=*/nullptr,
      iree_async_proactor_pool_options_default(), iree_allocator_system(),
      &params.proactor_pool));
  iree_hal_device_t* device = nullptr;
  iree_status_t status = iree_hal_driver_create_default_device(
      driver, &params, iree_allocator_system(), &device);
  iree_hal_device_release(device);
  iree_async_proactor_pool_release(params.proactor_pool);
  return status;
}

static iree_status_t Run(int argc, char** argv) {
  // Registries on several threads share the loaded plugins.
  std::vector<iree_status_t> statuses(8, iree_ok_status());
  std::vector<std::thread> threads;
  for (auto& status : statuses) {
    threads.emplace_back([&status] {
      iree_hal_driver_registry_t* registry = nullptr;
      status = AllocateRegistry(&registry);
      iree_hal_driver_registry_free(registry);
    });
  }
  for (auto& thread : threads) thread.join();
  iree_hal_driver_registry_t* registry = nullptr;
  iree_status_t status = AllocateRegistry(&registry);
  for (auto thread_status : statuses) {
    IREE_ASSERT(iree_status_code(thread_status) == iree_status_code(status));
    iree_status_free(thread_status);
  }

  if (iree_status_is_ok(status)) status = PrintDrivers(registry);
  if (iree_status_is_ok(status)) {
    iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);
  }
  iree_hal_driver_t* driver = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_hal_driver_registry_try_create(
        registry, iree_make_cstring_view(FLAG_driver), iree_allocator_system(),
        &driver);
  }
  // Drivers outlive the registry.
  iree_hal_driver_registry_free(registry);
  if (iree_status_is_ok(status)) status = CreateDevice(driver);
  iree_hal_driver_release(driver);
  return status;
}

int main(int argc, char** argv) {
  iree_status_t status = Run(argc, argv);
  if (iree_status_is_ok(status)) return EXIT_SUCCESS;
  iree_status_fprint(stderr, status);
  iree_status_free(status);
  return EXIT_FAILURE;
}
