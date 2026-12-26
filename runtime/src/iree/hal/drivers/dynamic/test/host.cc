// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Program for dynamic_test.py that hosts HAL plugins, also built as a library.
// Exits with the status code of the registration.

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <thread>
#include <vector>

#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/dynamic/api.h"
#include "iree/hal/drivers/local_sync/registration/driver_module.h"
#include "iree/hal/local/plugins/system_library_plugin.h"

#define REQUIRE(condition)                                            \
  do {                                                                \
    if (!(condition)) {                                               \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
      abort();                                                        \
    }                                                                 \
  } while (0)

static iree_hal_driver_registry_t* AllocateRegistry() {
  iree_hal_driver_registry_t* registry = nullptr;
  IREE_CHECK_OK(
      iree_hal_driver_registry_allocate(iree_allocator_system(), &registry));
  IREE_CHECK_OK(iree_hal_local_sync_driver_module_register(registry));
  return registry;
}

static iree_host_size_t DriverCount(iree_hal_driver_registry_t* registry) {
  iree_host_size_t count = 0;
  iree_hal_driver_info_t* infos = nullptr;
  IREE_CHECK_OK(iree_hal_driver_registry_enumerate(
      registry, iree_allocator_system(), &count, &infos));
  iree_allocator_free(iree_allocator_system(), infos);
  return count;
}

static iree_status_t CollisionNames(void*, iree_host_size_t* count,
                                    const iree_hal_driver_info_t** infos) {
  static const iree_hal_driver_info_t info = {IREE_SVL("fixture"),
                                              IREE_SVL("collision")};
  *count = 1;
  *infos = &info;
  return iree_ok_status();
}

IREE_API_EXPORT int host_probe(const char* mode) {
  auto* registry = AllocateRegistry();
  if (strcmp(mode, "collision") == 0) {
    static const iree_hal_driver_factory_t collision = {nullptr, CollisionNames,
                                                        nullptr};
    IREE_CHECK_OK(
        iree_hal_driver_registry_register_factory(registry, &collision));
  }
  iree_status_t status = iree_ok_status();
  if (strcmp(mode, "concurrent") == 0) {
    std::atomic<bool> start{false};
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
      threads.emplace_back([&] {
        while (!start.load()) std::this_thread::yield();
        auto result = iree_hal_register_dynamic_drivers(registry);
        if (!iree_status_is_ok(result)) ++failures;
        iree_status_free(result);
      });
    }
    start = true;
    for (auto& thread : threads) thread.join();
    printf("thread_failures=%d\n", failures.load());
    status = iree_hal_register_dynamic_drivers(registry);
  } else {
    status = iree_hal_register_dynamic_drivers(registry);
  }
  int code = iree_status_code(status);
  if (code) iree_status_fprint(stderr, status);
  iree_status_free(status);
  printf("code=%d drivers=%zu\n", code, DriverCount(registry));

  // An unrelated later environment cannot replace the original snapshot/error.
  setenv("IREE_DYNAMIC_HAL", "invalid", 1);
  auto repeat = iree_hal_register_dynamic_drivers(registry);
  REQUIRE(iree_status_code(repeat) == code);
  iree_status_free(repeat);

  if (strcmp(mode, "collision") == 0) {
    REQUIRE(code == IREE_STATUS_ALREADY_EXISTS);
    REQUIRE(DriverCount(registry) == 2);
    iree_hal_driver_registry_free(registry);
    registry = AllocateRegistry();
    IREE_CHECK_OK(iree_hal_register_dynamic_drivers(registry));
    printf("retry_drivers=%zu\n", DriverCount(registry));
    code = 0;
  }

  const char* path = getenv("FIXTURE_LIBRARY");
  void* image = path ? dlopen(path, RTLD_NOW | RTLD_NOLOAD) : nullptr;
  printf("mapped=%d\n", image != nullptr);
  if (!image) {
    iree_hal_driver_registry_free(registry);
    return code;
  }
  auto count = reinterpret_cast<int (*)(int)>(dlsym(image, "fixture_count"));
  auto owner = reinterpret_cast<void* (*)()>(dlsym(image, "fixture_registry"));
  REQUIRE(count && owner);
  REQUIRE(owner() == iree_hal_driver_registry_default());
  dlclose(image);
  char program[] = "fixture";
  char flag[] = "--fixture_value=29";
  char* args[] = {program, flag, nullptr};
  char** argv = args;
  int argc = 2;
  IREE_CHECK_OK(iree_flags_parse(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv));
  REQUIRE(count(5) == 29);
  printf("registrations=%d flag=%d\n", count(0), count(5));
  if (code) {
    REQUIRE(DriverCount(registry) == 1);
    iree_hal_driver_registry_free(registry);
    return code;
  }

  iree_hal_driver_t* driver = nullptr;
  IREE_CHECK_OK(iree_hal_driver_registry_try_create(
      registry, IREE_SV("fixture"), iree_allocator_system(), &driver));
  iree_hal_device_t* device = nullptr;
  auto params = iree_hal_device_create_params_default();
  IREE_CHECK_OK(iree_hal_driver_create_default_device(
      driver, &params, iree_allocator_system(), &device));
  iree_hal_driver_registry_free(registry);
  iree_host_size_t device_count = 0;
  iree_hal_device_info_t* infos = nullptr;
  IREE_CHECK_OK(iree_hal_driver_query_available_devices(
      driver, iree_allocator_system(), &device_count, &infos));
  REQUIRE(device_count == 1);
  iree_allocator_free(iree_allocator_system(), infos);
  iree_hal_driver_release(driver);

  iree_hal_executable_plugin_t* executable = nullptr;
  IREE_CHECK_OK(iree_hal_system_library_executable_plugin_load_from_file(
      path, 0, nullptr, iree_allocator_system(), &executable));
  iree_hal_executable_plugin_release(executable);
  REQUIRE(count(6) == 1 && count(7) == 1);
  REQUIRE(
      iree_string_view_equal(iree_hal_device_id(device), IREE_SV("fixture")));
  iree_hal_device_release(device);
  REQUIRE(count(1) == 1 && count(2) == 1 && count(3) == 1 && count(4) == 1);
  printf("lifetime=balanced executable=balanced\n");
  return 0;
}

int main(int argc, char** argv) {
  return host_probe(argc > 1 ? argv[1] : "load");
}
