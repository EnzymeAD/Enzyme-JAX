// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=shrink_wrap;slice_pad;noop_slice" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// Multiple slice users shrink both non-wrap dims (to their union bounding box)
// and the wrap dim's lhs/rhs halo amounts.
// CHECK-LABEL: func.func @shrink_multi_user_wrap
func.func @shrink_multi_user_wrap(%arg0: tensor<20x16x32xf32>)
    -> (tensor<4x12x35xf32>, tensor<4x12x34xf32>) {
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [4:9, 2:14, 0:32] : (tensor<20x16x32xf32>) -> tensor<5x12x32xf32>
  // CHECK: %[[W:.*]] = "enzymexla.wrap"(%[[PRE]]) <{dimension = 2 : i64, lhs = 3 : i64, rhs = 2 : i64}> : (tensor<5x12x32xf32>) -> tensor<5x12x37xf32>
  // CHECK: %[[S0:.*]] = stablehlo.slice %[[W]] [0:4, 0:12, 0:35] : (tensor<5x12x37xf32>) -> tensor<4x12x35xf32>
  // CHECK: %[[S1:.*]] = stablehlo.slice %[[W]] [1:5, 0:12, 3:37] : (tensor<5x12x37xf32>) -> tensor<4x12x34xf32>
  // CHECK: return %[[S0]], %[[S1]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 7 : i64, rhs = 7 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x46xf32>
  %s0 = stablehlo.slice %w [4:8, 2:14, 4:39] : (tensor<20x16x46xf32>) -> tensor<4x12x35xf32>
  %s1 = stablehlo.slice %w [5:9, 2:14, 7:41] : (tensor<20x16x46xf32>) -> tensor<4x12x34xf32>
  return %s0, %s1 : tensor<4x12x35xf32>, tensor<4x12x34xf32>
}

// -----

// When all slice users stay inside the interior along wrapDim, the wrap is
// eliminated directly onto %arg0 without introducing a redundant pre-slice.
// CHECK-LABEL: func.func @eliminate_interior_only_wrap
func.func @eliminate_interior_only_wrap(%arg0: tensor<20x16x32xf32>)
    -> (tensor<4x12x28xf32>, tensor<4x12x26xf32>) {
  // CHECK-NOT: enzymexla.wrap
  // CHECK: %[[S0:.*]] = stablehlo.slice %arg0 [4:8, 2:14, 2:30] : (tensor<20x16x32xf32>) -> tensor<4x12x28xf32>
  // CHECK: %[[S1:.*]] = stablehlo.slice %arg0 [5:9, 2:14, 4:30] : (tensor<20x16x32xf32>) -> tensor<4x12x26xf32>
  // CHECK: return %[[S0]], %[[S1]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  %s0 = stablehlo.slice %w [4:8, 2:14, 6:34] : (tensor<20x16x40xf32>) -> tensor<4x12x28xf32>
  %s1 = stablehlo.slice %w [5:9, 2:14, 8:34] : (tensor<20x16x40xf32>) -> tensor<4x12x26xf32>
  return %s0, %s1 : tensor<4x12x28xf32>, tensor<4x12x26xf32>
}

// -----

// Running inside EnzymeHLOOpt lets slice_pad fold the pre-slice directly into
// an upstream pad operand, eliminating the slice op completely.
// CHECK-LABEL: func.func @shrink_wrap_cascades_into_pad
func.func @shrink_wrap_cascades_into_pad(%arg0: tensor<12x32xf32>, %c: tensor<f32>)
    -> tensor<16x40xf32> {
  // CHECK-NOT: stablehlo.slice
  // CHECK: %[[PAD:.*]] = stablehlo.pad %arg0, %arg1, low = [2, 0], high = [2, 0], interior = [0, 0] : (tensor<12x32xf32>, tensor<f32>) -> tensor<16x32xf32>
  // CHECK: %[[W:.*]] = "enzymexla.wrap"(%[[PAD]]) <{dimension = 1 : i64, lhs = 4 : i64, rhs = 4 : i64}> : (tensor<16x32xf32>) -> tensor<16x40xf32>
  // CHECK-NEXT: return %[[W]]
  %p = stablehlo.pad %arg0, %c, low = [3, 0], high = [3, 0], interior = [0, 0]
       : (tensor<12x32xf32>, tensor<f32>) -> tensor<18x32xf32>
  %w = "enzymexla.wrap"(%p) <{dimension = 1 : i64, lhs = 5 : i64, rhs = 5 : i64}>
       : (tensor<18x32xf32>) -> tensor<18x42xf32>
  %s = stablehlo.slice %w [1:17, 1:41] : (tensor<18x42xf32>) -> tensor<16x40xf32>
  return %s : tensor<16x40xf32>
}

// -----

// When a non-slice user exists, leave the wrap untouched.
// CHECK-LABEL: func.func @keep_wrap_with_non_slice_user
func.func @keep_wrap_with_non_slice_user(%arg0: tensor<20x16x32xf32>)
    -> (tensor<4x12x34xf32>, tensor<20x16x40xf32>) {
  // CHECK: %[[W:.*]] = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}> : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  // CHECK: %[[S:.*]] = stablehlo.slice %[[W]] [4:8, 2:14, 3:37]
  // CHECK: return %[[S]], %[[W]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  %s = stablehlo.slice %w [4:8, 2:14, 3:37] : (tensor<20x16x40xf32>) -> tensor<4x12x34xf32>
  return %s, %w : tensor<4x12x34xf32>, tensor<20x16x40xf32>
}

// -----

// Strided slices keep their stride on the rebased slice after shrinking the
// non-wrap bounding box and wrap halo width.
// CHECK-LABEL: func.func @shrink_strided_slice_user
func.func @shrink_strided_slice_user(%arg0: tensor<20x16x32xf32>)
    -> tensor<4x6x17xf32> {
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [4:8, 2:14, 0:32] : (tensor<20x16x32xf32>) -> tensor<4x12x32xf32>
  // CHECK: %[[W:.*]] = "enzymexla.wrap"(%[[PRE]]) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x12x32xf32>) -> tensor<4x12x34xf32>
  // CHECK: %[[OUT:.*]] = stablehlo.slice %[[W]] [0:4, 0:12:2, 0:34:2] : (tensor<4x12x34xf32>) -> tensor<4x6x17xf32>
  // CHECK: return %[[OUT]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  %s = stablehlo.slice %w [4:8, 2:14:2, 3:37:2] : (tensor<20x16x40xf32>) -> tensor<4x6x17xf32>
  return %s : tensor<4x6x17xf32>
}

// -----

// Preserves sdy.sharding on the pre-slice and shrunk wrap, folding identity
// slices only when shardings match.
sdy.mesh @mesh = <["y"=2, "x"=2]>
// CHECK-LABEL: func.func @shrink_wrap_preserves_sharding
func.func @shrink_wrap_preserves_sharding(
    %arg0: tensor<20x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> tensor<4x12x34xf32> {
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [4:8, 2:14, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<20x16x32xf32>) -> tensor<4x12x32xf32>
  // CHECK: %[[W:.*]] = "enzymexla.wrap"(%[[PRE]]) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x12x32xf32>) -> tensor<4x12x34xf32>
  // CHECK-NEXT: return %[[W]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  %s = stablehlo.slice %w [4:8, 2:14, 3:37]
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<20x16x40xf32>) -> tensor<4x12x34xf32>
  return %s : tensor<4x12x34xf32>
}

// -----

// Interior-only wrap elimination does not drop an explicit sharding on the
// wrap when the slice itself has no sharding attribute.
sdy.mesh @mesh2 = <["y"=2, "x"=2]>
// CHECK-LABEL: func.func @eliminate_interior_wrap_preserves_sharding
func.func @eliminate_interior_wrap_preserves_sharding(%arg0: tensor<20x16x32xf32>)
    -> tensor<20x16x30xf32> {
  // CHECK-NOT: enzymexla.wrap
  // CHECK: %[[S:.*]] = stablehlo.slice %arg0 [0:20, 0:16, 1:31] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{}, {"y"}, {"x"}]>]>} : (tensor<20x16x32xf32>) -> tensor<20x16x30xf32>
  // CHECK-NEXT: return %[[S]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{}, {"y"}, {"x"}]>]>}
       : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  %s = stablehlo.slice %w [0:20, 0:16, 5:35]
       : (tensor<20x16x40xf32>) -> tensor<20x16x30xf32>
  return %s : tensor<20x16x30xf32>
}
