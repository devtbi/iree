# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# The tests run on the machine that builds them.
if(NOT IREE_BUILD_TESTS OR
   CMAKE_CROSSCOMPILING OR
   NOT IREE_EXPERIMENTAL_RUNTIME_DYNAMIC_PLUGINS OR
   NOT IREE_HAL_DRIVER_LOCAL_SYNC)
  return()
endif()

# Plugins use the runtime headers and definitions but link no runtime.
foreach(_PLUGIN "plugin" "missing_dependency_plugin")
  set(_TARGET iree_hal_drivers_dynamic_test_${_PLUGIN})
  add_library(${_TARGET} MODULE "plugin.c")
  target_link_libraries(${_TARGET} PRIVATE iree_defs)
  target_compile_options(${_TARGET} PRIVATE ${IREE_DEFAULT_COPTS})
  if(APPLE)
    target_link_options(${_TARGET} PRIVATE "-Wl,-undefined,dynamic_lookup")
  endif()
endforeach()
target_compile_definitions(iree_hal_drivers_dynamic_test_missing_dependency_plugin
  PRIVATE TEST_PLUGIN_MISSING_DEPENDENCY)

iree_cc_binary(
  NAME
    host
  SRCS
    "host.cc"
  DEPS
    iree::async::util::proactor_pool
    iree::base
    iree::base::threading
    iree::base::tooling::flags
    iree::hal
    iree::hal::drivers::dynamic
    iree::hal::drivers::local_sync::registration
  TESTONLY
)
set_target_properties(iree_hal_drivers_dynamic_test_host
  PROPERTIES ENABLE_EXPORTS ON)

if(Python3_EXECUTABLE)
  iree_local_py_test(
    NAME
      dynamic_test
    SRC
      "dynamic_test.py"
    ARGS
      "$<TARGET_FILE:iree_hal_drivers_dynamic_test_host>"
      "$<TARGET_FILE:iree_hal_drivers_dynamic_test_plugin>"
      "$<TARGET_FILE:iree_hal_drivers_dynamic_test_missing_dependency_plugin>"
    LABELS
      "hostonly"
    SCRIPT
  )
endif()
