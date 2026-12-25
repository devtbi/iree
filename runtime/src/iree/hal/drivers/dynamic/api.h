// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_DYNAMIC_API_H_
#define IREE_HAL_DRIVERS_DYNAMIC_API_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Registers the drivers of all HAL plugins named by the IREE_DYNAMIC_HAL
// environment variable with |registry|. The variable holds a comma-separated
// list of `<id>=<path>` entries. Each library must export
//   iree_status_t iree_hal_<id>_driver_module_register(
//       iree_hal_driver_registry_t* registry);
// and is built against the same runtime as the host. See README.md.
//
// Must be called after registering built-in drivers, as plugins cannot replace
// them, and before parsing flags, as plugins may define flags.
//
// The variable is read and the libraries are loaded once per process, on the
// first call. If that fails then all calls return the same error. Libraries are
// never unloaded. Registration functions must not call this function.
IREE_API_EXPORT iree_status_t
iree_hal_register_dynamic_drivers(iree_hal_driver_registry_t* registry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_DYNAMIC_API_H_
