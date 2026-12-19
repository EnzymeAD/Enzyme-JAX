//===- EnzymeXLACAPITest.cpp - Target policy & C-API tests ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/enzyme_ad/jax/Integrations/c/EnzymeXLA.h"
#include "src/enzyme_ad/jax/TargetPolicy.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

namespace {

using mlir::enzymexla::getTargetPolicy;
using mlir::enzymexla::isGpuBackend;
using mlir::enzymexla::TargetPolicy;

#if INTPTR_MAX == INT64_MAX
static_assert(offsetof(EnzymeXLATransformPassesTargetOptions, version) == 0);
static_assert(offsetof(EnzymeXLATransformPassesTargetOptions, flags) == 4);
static_assert(offsetof(EnzymeXLATransformPassesTargetOptions, backend) == 8);
static_assert(sizeof(EnzymeXLATransformPassesTargetOptions) == 16);
#endif

EnzymeXLATransformPassesOptions makeDefaultOptions() {
  EnzymeXLATransformPassesOptions opts{};
  opts.max_constant_threshold = 1024;
  opts.while_unroll_threshold = 4;
  opts.enable_pad_optimization_passes = true;
  opts.enable_dot_formation_passes = true;
  opts.max_reused_const_prop_size = 1024;
  return opts;
}

bool hasToken(const std::string &list, std::string_view token) {
  size_t start = 0;
  while (start <= list.size()) {
    size_t sep = list.find(';', start);
    std::string_view item =
        sep == std::string::npos
            ? std::string_view(list).substr(start)
            : std::string_view(list).substr(start, sep - start);
    if (item == token)
      return true;
    if (sep == std::string::npos)
      break;
    start = sep + 1;
  }
  return false;
}

void expectGenericTokens(const std::string &list) {
  EXPECT_TRUE(hasToken(list, "select_comp_iota_const_simplify"));
  EXPECT_TRUE(hasToken(list, "select_comp_iota_to_dus"));
  EXPECT_TRUE(hasToken(list, "select_pad_to_dus<1>"));
  EXPECT_TRUE(hasToken(list, "add_pad_pad_to_concat<1>"));
  EXPECT_TRUE(hasToken(list, "binop_pad_to_concat_add<1>"));
  EXPECT_TRUE(hasToken(list, "binop_pad_to_concat_mul<1>"));
}

TEST(TargetPolicyTest, GpuBackendDetectionAndDefaults) {
  EXPECT_TRUE(isGpuBackend("cuda"));
  EXPECT_TRUE(isGpuBackend("CUDA_0"));
  EXPECT_TRUE(isGpuBackend("rocm"));
  EXPECT_TRUE(isGpuBackend("ROCM_1"));
  EXPECT_TRUE(isGpuBackend("gpu"));
  EXPECT_TRUE(isGpuBackend("xla-gpu"));

  EXPECT_FALSE(isGpuBackend(""));
  EXPECT_FALSE(isGpuBackend("tpu"));
  EXPECT_FALSE(isGpuBackend("xla-tpu"));
  EXPECT_FALSE(isGpuBackend("cpu"));
  EXPECT_FALSE(isGpuBackend("julia-cpu"));
  EXPECT_FALSE(isGpuBackend("xla-cpu"));
  EXPECT_FALSE(isGpuBackend("metal"));

  TargetPolicy generic = getTargetPolicy("");
  EXPECT_TRUE(generic.enableSelectToConcat);
  EXPECT_FALSE(generic.skipMinorDimPadToConcat);

  TargetPolicy tpu = getTargetPolicy("tpu");
  EXPECT_TRUE(tpu.enableSelectToConcat);
  EXPECT_FALSE(tpu.skipMinorDimPadToConcat);

  TargetPolicy gpu = getTargetPolicy("cuda", /*preAD=*/false);
  EXPECT_FALSE(gpu.enableSelectToConcat);
  EXPECT_TRUE(gpu.skipMinorDimPadToConcat);

  TargetPolicy gpuPreAD = getTargetPolicy("cuda", /*preAD=*/true);
  EXPECT_TRUE(gpuPreAD.enableSelectToConcat);
  EXPECT_TRUE(gpuPreAD.skipMinorDimPadToConcat);
}

TEST(EnzymeXLACapiTest, GenericAndLegacyOutputsPinExpectedTokens) {
  EnzymeXLATransformPassesOptions opts = makeDefaultOptions();
  char *legacyMain = nullptr;
  char *legacyLower = nullptr;
  enzymexlaGetTransformPassesList(&opts, &legacyMain, &legacyLower);
  ASSERT_NE(legacyMain, nullptr);
  ASSERT_NE(legacyLower, nullptr);
  expectGenericTokens(legacyMain);

  auto checkMatchesLegacy =
      [&](const EnzymeXLATransformPassesTargetOptions *target) {
        char *mainOut = nullptr;
        char *lowerOut = nullptr;
        ASSERT_TRUE(enzymexlaGetTransformPassesListForTarget(
            &opts, target, &mainOut, &lowerOut));
        EXPECT_STREQ(legacyMain, mainOut);
        EXPECT_STREQ(legacyLower, lowerOut);
        expectGenericTokens(mainOut);
        enzymexlaFreeTransformPassesList(mainOut);
        enzymexlaFreeTransformPassesList(lowerOut);
      };

  // NULL target, v1 empty/NULL backend, and unrecognized backend all produce
  // the legacy generic list.
  checkMatchesLegacy(nullptr);

  EnzymeXLATransformPassesTargetOptions v1Null{};
  v1Null.version = ENZYMEXLA_TRANSFORM_TARGET_OPTIONS_VERSION_1;
  checkMatchesLegacy(&v1Null);

  EnzymeXLATransformPassesTargetOptions v1Empty{};
  v1Empty.version = ENZYMEXLA_TRANSFORM_TARGET_OPTIONS_VERSION_1;
  v1Empty.backend = "";
  checkMatchesLegacy(&v1Empty);

  EnzymeXLATransformPassesTargetOptions v1Unknown{};
  v1Unknown.version = ENZYMEXLA_TRANSFORM_TARGET_OPTIONS_VERSION_1;
  v1Unknown.backend = "metal";
  checkMatchesLegacy(&v1Unknown);

  enzymexlaFreeTransformPassesList(legacyMain);
  enzymexlaFreeTransformPassesList(legacyLower);
}

TEST(EnzymeXLACapiTest, RejectsInvalidInputsAndResetsOutputs) {
  EnzymeXLATransformPassesOptions opts = makeDefaultOptions();
  char *sentinel = reinterpret_cast<char *>(static_cast<uintptr_t>(0x1));

  auto expectRejectsAndResets =
      [&](const EnzymeXLATransformPassesOptions *inOpts,
          const EnzymeXLATransformPassesTargetOptions *inTarget) {
        char *mainOut = sentinel;
        char *lowerOut = sentinel;
        EXPECT_FALSE(enzymexlaGetTransformPassesListForTarget(
            inOpts, inTarget, &mainOut, &lowerOut));
        EXPECT_EQ(mainOut, nullptr);
        EXPECT_EQ(lowerOut, nullptr);
      };

  // Zero-initialized target struct (version == 0) is rejected so callers cannot
  // silently drop target fields.
  EnzymeXLATransformPassesTargetOptions zeroVer{};
  zeroVer.backend = "cuda";
  expectRejectsAndResets(&opts, &zeroVer);

  // Unknown future version is rejected.
  EnzymeXLATransformPassesTargetOptions badVer{};
  badVer.version = 2;
  expectRejectsAndResets(&opts, &badVer);

  // Unknown flag bits are rejected.
  EnzymeXLATransformPassesTargetOptions badFlags{};
  badFlags.version = ENZYMEXLA_TRANSFORM_TARGET_OPTIONS_VERSION_1;
  badFlags.flags = 1u << 7;
  expectRejectsAndResets(&opts, &badFlags);

  // Null options, null excluded_passes array, or null element inside
  // excluded_passes are rejected.
  expectRejectsAndResets(nullptr, nullptr);

  EnzymeXLATransformPassesOptions badExcluded = opts;
  badExcluded.excluded_passes = nullptr;
  badExcluded.num_excluded_passes = 1;
  expectRejectsAndResets(&badExcluded, nullptr);

  const char *nullExcludedElem[] = {"add_pad_pad_to_concat", nullptr};
  EnzymeXLATransformPassesOptions badExcludedElem = opts;
  badExcludedElem.excluded_passes = nullExcludedElem;
  badExcludedElem.num_excluded_passes = 2;
  expectRejectsAndResets(&badExcludedElem, nullptr);

  // Null output pointers are rejected and any non-null sibling output is reset.
  char *mainOut = sentinel;
  char *lowerOut = sentinel;
  EXPECT_FALSE(enzymexlaGetTransformPassesListForTarget(&opts, nullptr, nullptr,
                                                        &lowerOut));
  EXPECT_EQ(lowerOut, nullptr);
  EXPECT_FALSE(enzymexlaGetTransformPassesListForTarget(&opts, nullptr,
                                                        &mainOut, nullptr));
  EXPECT_EQ(mainOut, nullptr);
}

TEST(EnzymeXLACapiTest, GpuTpuSplitAndExcludedPrecedence) {
  EnzymeXLATransformPassesOptions opts = makeDefaultOptions();
  EnzymeXLATransformPassesTargetOptions target{};
  target.version = ENZYMEXLA_TRANSFORM_TARGET_OPTIONS_VERSION_1;

  char *tpuMain = nullptr;
  char *tpuLower = nullptr;
  target.backend = "tpu";
  ASSERT_TRUE(enzymexlaGetTransformPassesListForTarget(&opts, &target, &tpuMain,
                                                       &tpuLower));
  expectGenericTokens(tpuMain);
  enzymexlaFreeTransformPassesList(tpuMain);
  enzymexlaFreeTransformPassesList(tpuLower);

  char *gpuMain = nullptr;
  char *gpuLower = nullptr;
  target.backend = "cuda";
  target.flags = ENZYMEXLA_TRANSFORM_FLAG_NONE;
  ASSERT_TRUE(enzymexlaGetTransformPassesListForTarget(&opts, &target, &gpuMain,
                                                       &gpuLower));
  std::string gpuStr(gpuMain);
  EXPECT_FALSE(hasToken(gpuStr, "select_comp_iota_const_simplify"));
  EXPECT_FALSE(hasToken(gpuStr, "select_comp_iota_to_dus"));
  EXPECT_FALSE(hasToken(gpuStr, "select_pad_to_dus<1>"));
  EXPECT_TRUE(hasToken(gpuStr, "add_pad_pad_to_concat<1>(1)"));
  EXPECT_TRUE(hasToken(gpuStr, "binop_pad_to_concat_add<1>(1)"));
  EXPECT_TRUE(hasToken(gpuStr, "binop_pad_to_concat_mul<1>(1)"));
  enzymexlaFreeTransformPassesList(gpuMain);
  enzymexlaFreeTransformPassesList(gpuLower);

  // PRE_AD re-enables select-to-concat on GPU while keeping minor-dim pad skip.
  char *gpuPreMain = nullptr;
  char *gpuPreLower = nullptr;
  target.flags = ENZYMEXLA_TRANSFORM_FLAG_PRE_AD;
  ASSERT_TRUE(enzymexlaGetTransformPassesListForTarget(
      &opts, &target, &gpuPreMain, &gpuPreLower));
  std::string gpuPreStr(gpuPreMain);
  EXPECT_TRUE(hasToken(gpuPreStr, "select_comp_iota_const_simplify"));
  EXPECT_TRUE(hasToken(gpuPreStr, "select_comp_iota_to_dus"));
  EXPECT_TRUE(hasToken(gpuPreStr, "select_pad_to_dus<1>"));
  EXPECT_TRUE(hasToken(gpuPreStr, "add_pad_pad_to_concat<1>(1)"));
  EXPECT_TRUE(hasToken(gpuPreStr, "binop_pad_to_concat_add<1>(1)"));
  EXPECT_TRUE(hasToken(gpuPreStr, "binop_pad_to_concat_mul<1>(1)"));
  enzymexlaFreeTransformPassesList(gpuPreMain);
  enzymexlaFreeTransformPassesList(gpuPreLower);

  // excluded_passes still removes target-enabled and parameterized patterns.
  const char *excluded[] = {"select_comp_iota_const_simplify",
                            "add_pad_pad_to_concat", "binop_pad_to_concat_add"};
  opts.excluded_passes = excluded;
  opts.num_excluded_passes = 3;
  char *exclMain = nullptr;
  char *exclLower = nullptr;
  ASSERT_TRUE(enzymexlaGetTransformPassesListForTarget(&opts, &target,
                                                       &exclMain, &exclLower));
  std::string exclStr(exclMain);
  EXPECT_FALSE(hasToken(exclStr, "select_comp_iota_const_simplify"));
  EXPECT_FALSE(hasToken(exclStr, "add_pad_pad_to_concat<1>(1)"));
  EXPECT_FALSE(hasToken(exclStr, "binop_pad_to_concat_add<1>(1)"));
  EXPECT_TRUE(hasToken(exclStr, "binop_pad_to_concat_mul<1>(1)"));
  enzymexlaFreeTransformPassesList(exclMain);
  enzymexlaFreeTransformPassesList(exclLower);
}

} // namespace
