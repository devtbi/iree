// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_DYNAMIC_API_H_
#define IREE_HAL_DRIVERS_DYNAMIC_API_H_

#include "iree/base/api.h"
#include "iree/hal/driver_registry.h"

#ifdef __cplusplus
extern "C" {
#endif

// Adds the drivers of all HAL plugins named by the IREE_DYNAMIC_HAL environment
// variable to |registry|. The variable holds a comma-separated list of
// `<id>=<path>` entries. Each library must export
//   iree_status_t iree_hal_<id>_driver_module_register(
//       iree_hal_driver_registry_t* registry);
// and is built against the same runtime as the host. See README.md. Requires a
// POSIX host.
//
// Call before parsing flags, as plugins may define flags, and before using
// drivers. Neither flag parsing nor changes of the environment may run
// concurrently with the first call.
//
// The variable is read and the libraries are loaded once per process, on the
// first call. Concurrent calls wait for it. If it fails, all calls return the
// same error. Recursive calls, such as from a plugin, are an error if they are
// on the same thread. On another thread, they deadlock if the plugin waits for
// them.
//
// Either all drivers are added or none. A driver name that |registry| already
// has is an error, but the drivers can still be added to another registry.
// Adding them to the same registry again has no effect.
//
// Registration functions may only add factories to the registry they are given,
// which is not |registry|. The factories must be immutable and live as long as
// the library. Libraries are never unloaded, even on failure, as they may have
// registered flags.
IREE_API_EXPORT iree_status_t
iree_hal_register_dynamic_drivers(iree_hal_driver_registry_t* registry);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVERS_DYNAMIC_API_H_
