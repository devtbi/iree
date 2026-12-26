// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver_registry.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace iree::hal {
namespace {

struct Factory {
  std::vector<iree_hal_driver_info_t> infos;
  bool fail = false;
  iree_hal_driver_registry_t* query_once = nullptr;
  iree_hal_driver_factory_t factory = {this, Enumerate, nullptr};

  explicit Factory(const char* name) { SetNames({name}); }
  void SetNames(std::initializer_list<const char*> names) {
    infos.clear();
    for (auto name : names) {
      infos.push_back({iree_make_cstring_view(name), IREE_SV("test driver")});
    }
  }
  static iree_status_t Enumerate(void* self, iree_host_size_t* count,
                                 const iree_hal_driver_info_t** infos) {
    auto* factory = static_cast<Factory*>(self);
    if (factory->fail) return iree_make_status(IREE_STATUS_UNAVAILABLE);
    if (factory->query_once) {
      iree_host_size_t other_count = 0;
      iree_hal_driver_info_t* other_infos = nullptr;
      IREE_RETURN_IF_ERROR(iree_hal_driver_registry_enumerate(
          factory->query_once, iree_allocator_system(), &other_count,
          &other_infos));
      iree_allocator_free(iree_allocator_system(), other_infos);
      factory->query_once = nullptr;
    }
    *count = factory->infos.size();
    *infos = factory->infos.data();
    return iree_ok_status();
  }
};

class RegistryImportTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(
        iree_hal_driver_registry_allocate(iree_allocator_system(), &source_));
    IREE_ASSERT_OK(
        iree_hal_driver_registry_allocate(iree_allocator_system(), &target_));
    IREE_ASSERT_OK(
        iree_hal_driver_registry_register_factory(target_, &sentinel_.factory));
  }
  void TearDown() override {
    iree_hal_driver_registry_free(source_);
    iree_hal_driver_registry_free(target_);
  }
  std::vector<std::string> Names(iree_hal_driver_registry_t* registry) {
    iree_host_size_t count = 0;
    iree_hal_driver_info_t* infos = nullptr;
    IREE_CHECK_OK(iree_hal_driver_registry_enumerate(
        registry, iree_allocator_system(), &count, &infos));
    std::vector<std::string> names;
    for (iree_host_size_t i = 0; i < count; ++i) {
      names.emplace_back(infos[i].driver_name.data, infos[i].driver_name.size);
    }
    iree_allocator_free(iree_allocator_system(), infos);
    return names;
  }
  Factory sentinel_{"sentinel"};
  iree_hal_driver_registry_t* source_ = nullptr;
  iree_hal_driver_registry_t* target_ = nullptr;
};

TEST_F(RegistryImportTest, PreservesOrderAndSkipsRepeatedPointers) {
  Factory first("first"), second("second");
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &first.factory));
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &second.factory));
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(target_, &first.factory));
  IREE_ASSERT_OK(iree_hal_driver_registry_import(source_, target_));
  IREE_ASSERT_OK(iree_hal_driver_registry_import(source_, target_));
  IREE_ASSERT_OK(iree_hal_driver_registry_import(target_, target_));
  EXPECT_EQ(Names(target_),
            (std::vector<std::string>{"sentinel", "first", "second"}));
  EXPECT_EQ(Names(source_), (std::vector<std::string>{"first", "second"}));
}

TEST_F(RegistryImportTest, EnumerationCanQueryOtherRegistry) {
  Factory source("source");
  source.query_once = target_;
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &source.factory));
  IREE_ASSERT_OK(iree_hal_driver_registry_import(source_, target_));
  EXPECT_EQ(Names(target_), (std::vector<std::string>{"sentinel", "source"}));
}

TEST_F(RegistryImportTest, CollisionDoesNotPublishEarlierFactory) {
  Factory existing("existing"), good("good"), collision("existing");
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(target_, &existing.factory));
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &good.factory));
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &collision.factory));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ALREADY_EXISTS,
                        iree_hal_driver_registry_import(source_, target_));
  EXPECT_EQ(Names(target_), (std::vector<std::string>{"sentinel", "existing"}));
}

TEST_F(RegistryImportTest, RejectsNamesDuplicatedWithinSource) {
  Factory first("same"), second("same");
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &first.factory));
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &second.factory));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ALREADY_EXISTS,
                        iree_hal_driver_registry_import(source_, target_));
  EXPECT_EQ(Names(target_), (std::vector<std::string>{"sentinel"}));
}

TEST_F(RegistryImportTest, RejectsNamesDuplicatedWithinFactory) {
  Factory factory("same");
  factory.SetNames({"same", "same"});
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &factory.factory));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ALREADY_EXISTS,
                        iree_hal_driver_registry_import(source_, target_));
  EXPECT_EQ(Names(target_), (std::vector<std::string>{"sentinel"}));
}

TEST_F(RegistryImportTest, RejectsEmptyName) {
  Factory factory("");
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &factory.factory));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        iree_hal_driver_registry_import(source_, target_));
  EXPECT_EQ(Names(target_), (std::vector<std::string>{"sentinel"}));
}

TEST_F(RegistryImportTest, EnumerationErrorLeavesDestinationUnchanged) {
  Factory good("good"), bad("bad");
  bad.fail = true;
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &good.factory));
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &bad.factory));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNAVAILABLE,
                        iree_hal_driver_registry_import(source_, target_));
  EXPECT_EQ(Names(target_), (std::vector<std::string>{"sentinel"}));
}

TEST_F(RegistryImportTest, CapacityErrorLeavesDestinationUnchanged) {
  std::array<std::string, 32> names;
  std::vector<std::unique_ptr<Factory>> factories;
  bool full = false;
  for (size_t i = 0; i < names.size(); ++i) {
    names[i] = "driver" + std::to_string(i);
    factories.emplace_back(new Factory(names[i].c_str()));
    auto status = iree_hal_driver_registry_register_factory(
        target_, &factories.back()->factory);
    if (!iree_status_is_ok(status)) {
      EXPECT_EQ(iree_status_code(status), IREE_STATUS_RESOURCE_EXHAUSTED);
      iree_status_free(status);
      full = true;
      break;
    }
  }
  ASSERT_TRUE(full);
  const auto before = Names(target_);
  Factory extra("extra");
  IREE_ASSERT_OK(
      iree_hal_driver_registry_register_factory(source_, &extra.factory));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        iree_hal_driver_registry_import(source_, target_));
  EXPECT_EQ(Names(target_), before);
}

}  // namespace
}  // namespace iree::hal
