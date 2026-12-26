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
function(_add_test_plugin NAME SRC)
  set(_TARGET iree_hal_drivers_dynamic_test_${NAME})
  add_library(${_TARGET} MODULE "${SRC}")
  target_link_libraries(${_TARGET} PRIVATE iree_defs)
  target_compile_options(${_TARGET} PRIVATE ${IREE_DEFAULT_COPTS})
  target_compile_definitions(${_TARGET} PRIVATE ${ARGN})
  if(APPLE)
    target_link_options(${_TARGET} PRIVATE "-Wl,-undefined,dynamic_lookup")
  endif()
endfunction()

# For the tests of the tools and Python bindings.
_add_test_plugin(plugin "plugin.c")
_add_test_plugin(missing_dependency_plugin "plugin.c"
  TEST_PLUGIN_MISSING_DEPENDENCY)

if(NOT IREE_HAL_EXECUTABLE_PLUGIN_SYSTEM_LIBRARY OR NOT Python3_EXECUTABLE)
  return()
endif()

_add_test_plugin(fixture "fixture.c")

set(_HOST_DEPS
  iree::base
  iree::base::tooling::flags
  iree::hal
  iree::hal::drivers::dynamic
  iree::hal::drivers::local_sync::registration
  iree::hal::local::executable_plugin_manager
  iree::hal::local::plugins::system_library_plugin
)

iree_cc_binary(
  NAME
    host
  SRCS
    "host.cc"
  DEPS
    ${_HOST_DEPS}
  TESTONLY
)
set_target_properties(iree_hal_drivers_dynamic_test_host
  PROPERTIES ENABLE_EXPORTS ON)

iree_cc_library(
  NAME
    host_shared
  SRCS
    "host.cc"
  DEPS
    ${_HOST_DEPS}
  SHARED
  TESTONLY
)

iree_local_py_test(
  NAME
    dynamic_test
  SRC
    "dynamic_test.py"
  ARGS
    "$<TARGET_FILE:iree_hal_drivers_dynamic_test_host>"
    "$<TARGET_FILE:iree_hal_drivers_dynamic_test_fixture>"
    "$<TARGET_FILE:iree_hal_drivers_dynamic_test_host_shared>"
  LABELS
    "hostonly"
    # Python cannot load host_shared if it is built with a sanitizer.
    "noasan"
    "notsan"
  SCRIPT
)
