// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=shrink_extend;slice_pad;noop_slice" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// Multiple slice users pre-slice non-extend dims to their union bounding box
// and drop an unused rhs halo while preserving the used lhs halo.
// CHECK-LABEL: func.func @shrink_multi_user_extend
func.func @shrink_multi_user_extend(%arg0: tensor<20x16x32xf32>)
    -> (tensor<4x12x34xf32>, tensor<4x12x32xf32>) {
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [4:9, 2:14, 0:32] : (tensor<20x16x32xf32>) -> tensor<5x12x32xf32>
  // CHECK: %[[E:.*]] = "enzymexla.extend"(%[[PRE]]) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 0 : i64}> : (tensor<5x12x32xf32>) -> tensor<5x12x34xf32>
  // CHECK: %[[S0:.*]] = stablehlo.slice %[[E]] [0:4, 0:12, 0:34] : (tensor<5x12x34xf32>) -> tensor<4x12x34xf32>
  // CHECK: %[[S1:.*]] = stablehlo.slice %[[E]] [1:5, 0:12, 2:34] : (tensor<5x12x34xf32>) -> tensor<4x12x32xf32>
  // CHECK: return %[[S0]], %[[S1]]
  %e = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x36xf32>
  %s0 = stablehlo.slice %e [4:8, 2:14, 0:34] : (tensor<20x16x36xf32>) -> tensor<4x12x34xf32>
  %s1 = stablehlo.slice %e [5:9, 2:14, 2:34] : (tensor<20x16x36xf32>) -> tensor<4x12x32xf32>
  return %s0, %s1 : tensor<4x12x34xf32>, tensor<4x12x32xf32>
}

// -----

// Unlike wrap, extend(x, lhs, rhs) is concat(x[0:lhs], x, x[n-rhs:n]), so a
// partially accessed lhs/rhs halo MUST NOT be trimmed to a smaller non-zero
// width; only orthogonal dims pre-slice.
// CHECK-LABEL: func.func @keep_extend_partial_halo_width
func.func @keep_extend_partial_halo_width(%arg0: tensor<6x16x32xf32>)
    -> tensor<4x16x34xf32> {
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [1:5, 0:16, 0:32] : (tensor<6x16x32xf32>) -> tensor<4x16x32xf32>
  // CHECK: %[[E:.*]] = "enzymexla.extend"(%[[PRE]]) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}> : (tensor<4x16x32xf32>) -> tensor<4x16x36xf32>
  // CHECK: %[[S:.*]] = stablehlo.slice %[[E]] [0:4, 0:16, 1:35] : (tensor<4x16x36xf32>) -> tensor<4x16x34xf32>
  // CHECK: return %[[S]]
  %e = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}>
       : (tensor<6x16x32xf32>) -> tensor<6x16x36xf32>
  %s = stablehlo.slice %e [1:5, 0:16, 1:35] : (tensor<6x16x36xf32>) -> tensor<4x16x34xf32>
  return %s : tensor<4x16x34xf32>
}

// -----

// When orthogonal dims are full-width and both halos are partially read, do not
// rewrite the extend.
// CHECK-LABEL: func.func @no_change_full_width_partial_halo
func.func @no_change_full_width_partial_halo(%arg0: tensor<6x16x32xf32>)
    -> tensor<6x16x34xf32> {
  // CHECK-NEXT: %[[E:.*]] = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}> : (tensor<6x16x32xf32>) -> tensor<6x16x36xf32>
  // CHECK-NEXT: %[[S:.*]] = stablehlo.slice %[[E]] [0:6, 0:16, 1:35] : (tensor<6x16x36xf32>) -> tensor<6x16x34xf32>
  // CHECK-NEXT: return %[[S]]
  %e = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}>
       : (tensor<6x16x32xf32>) -> tensor<6x16x36xf32>
  %s = stablehlo.slice %e [0:6, 0:16, 1:35] : (tensor<6x16x36xf32>) -> tensor<6x16x34xf32>
  return %s : tensor<6x16x34xf32>
}

// -----

// When all slice users stay inside the interior along extendDim, the extend is
// eliminated directly onto %arg0 without introducing a redundant pre-slice.
// CHECK-LABEL: func.func @eliminate_interior_only_extend
func.func @eliminate_interior_only_extend(%arg0: tensor<20x16x32xf32>)
    -> (tensor<4x12x28xf32>, tensor<4x12x26xf32>) {
  // CHECK-NOT: enzymexla.extend
  // CHECK: %[[S0:.*]] = stablehlo.slice %arg0 [4:8, 2:14, 2:30] : (tensor<20x16x32xf32>) -> tensor<4x12x28xf32>
  // CHECK: %[[S1:.*]] = stablehlo.slice %arg0 [5:9, 2:14, 4:30] : (tensor<20x16x32xf32>) -> tensor<4x12x26xf32>
  // CHECK: return %[[S0]], %[[S1]]
  %e = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  %s0 = stablehlo.slice %e [4:8, 2:14, 6:34] : (tensor<20x16x40xf32>) -> tensor<4x12x28xf32>
  %s1 = stablehlo.slice %e [5:9, 2:14, 8:34] : (tensor<20x16x40xf32>) -> tensor<4x12x26xf32>
  return %s0, %s1 : tensor<4x12x28xf32>, tensor<4x12x26xf32>
}

// -----

// Running inside EnzymeHLOOpt lets slice_pad fold the pre-slice directly into
// an upstream pad operand, eliminating the slice op completely.
// CHECK-LABEL: func.func @shrink_extend_cascades_into_pad
func.func @shrink_extend_cascades_into_pad(%arg0: tensor<12x32xf32>, %c: tensor<f32>)
    -> tensor<16x34xf32> {
  // CHECK-NOT: stablehlo.slice
  // CHECK: %[[PAD:.*]] = stablehlo.pad %arg0, %arg1, low = [2, 0], high = [2, 0], interior = [0, 0] : (tensor<12x32xf32>, tensor<f32>) -> tensor<16x32xf32>
  // CHECK: %[[E:.*]] = "enzymexla.extend"(%[[PAD]]) <{dimension = 1 : i64, lhs = 2 : i64, rhs = 0 : i64}> : (tensor<16x32xf32>) -> tensor<16x34xf32>
  // CHECK-NEXT: return %[[E]]
  %p = stablehlo.pad %arg0, %c, low = [3, 0], high = [3, 0], interior = [0, 0]
       : (tensor<12x32xf32>, tensor<f32>) -> tensor<18x32xf32>
  %e = "enzymexla.extend"(%p) <{dimension = 1 : i64, lhs = 2 : i64, rhs = 2 : i64}>
       : (tensor<18x32xf32>) -> tensor<18x36xf32>
  %s = stablehlo.slice %e [1:17, 0:34] : (tensor<18x36xf32>) -> tensor<16x34xf32>
  return %s : tensor<16x34xf32>
}

// -----

// When a non-slice user exists, leave the extend untouched.
// CHECK-LABEL: func.func @keep_extend_with_non_slice_user
func.func @keep_extend_with_non_slice_user(%arg0: tensor<20x16x32xf32>)
    -> (tensor<4x12x34xf32>, tensor<20x16x36xf32>) {
  // CHECK: %[[E:.*]] = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}> : (tensor<20x16x32xf32>) -> tensor<20x16x36xf32>
  // CHECK: %[[S:.*]] = stablehlo.slice %[[E]] [4:8, 2:14, 0:34]
  // CHECK: return %[[S]], %[[E]]
  %e = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x36xf32>
  %s = stablehlo.slice %e [4:8, 2:14, 0:34] : (tensor<20x16x36xf32>) -> tensor<4x12x34xf32>
  return %s, %e : tensor<4x12x34xf32>, tensor<20x16x36xf32>
}

// -----

// Strided slices keep their stride on the rebased slice.
// CHECK-LABEL: func.func @shrink_strided_slice_user
func.func @shrink_strided_slice_user(%arg0: tensor<20x16x32xf32>)
    -> tensor<4x6x17xf32> {
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [4:8, 2:14, 0:32] : (tensor<20x16x32xf32>) -> tensor<4x12x32xf32>
  // CHECK: %[[E:.*]] = "enzymexla.extend"(%[[PRE]]) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 0 : i64}> : (tensor<4x12x32xf32>) -> tensor<4x12x34xf32>
  // CHECK: %[[OUT:.*]] = stablehlo.slice %[[E]] [0:4, 0:12:2, 0:34:2] : (tensor<4x12x34xf32>) -> tensor<4x6x17xf32>
  // CHECK: return %[[OUT]]
  %e = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x36xf32>
  %s = stablehlo.slice %e [4:8, 2:14:2, 0:34:2] : (tensor<20x16x36xf32>) -> tensor<4x6x17xf32>
  return %s : tensor<4x6x17xf32>
}

// -----

// Preserves sdy.sharding on the pre-slice and shrunk extend, folding identity
// slices only when shardings match.
sdy.mesh @mesh = <["y"=2, "x"=2]>
// CHECK-LABEL: func.func @shrink_extend_preserves_sharding
func.func @shrink_extend_preserves_sharding(
    %arg0: tensor<6x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> tensor<4x114x112xf32> {
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [1:5, 0:112, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<6x112x112xf32>) -> tensor<4x112x112xf32>
  // CHECK: %[[E:.*]] = "enzymexla.extend"(%[[PRE]]) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x114x112xf32>
  // CHECK-NEXT: return %[[E]]
  %e = "enzymexla.extend"(%arg0) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 1 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<6x112x112xf32>) -> tensor<6x114x112xf32>
  %s = stablehlo.slice %e [1:5, 0:114, 0:112]
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<6x114x112xf32>) -> tensor<4x114x112xf32>
  return %s : tensor<4x114x112xf32>
}

// -----

// Interior-only extend elimination does not drop an explicit sharding on the
// extend when the slice itself has no sharding attribute.
sdy.mesh @mesh2 = <["y"=2, "x"=2]>
// CHECK-LABEL: func.func @eliminate_interior_extend_preserves_sharding
func.func @eliminate_interior_extend_preserves_sharding(%arg0: tensor<20x16x32xf32>)
    -> tensor<20x16x30xf32> {
  // CHECK-NOT: enzymexla.extend
  // CHECK: %[[S:.*]] = stablehlo.slice %arg0 [0:20, 0:16, 1:31] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{}, {"y"}, {"x"}]>]>} : (tensor<20x16x32xf32>) -> tensor<20x16x30xf32>
  // CHECK-NEXT: return %[[S]]
  %e = "enzymexla.extend"(%arg0) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{}, {"y"}, {"x"}]>]>}
       : (tensor<20x16x32xf32>) -> tensor<20x16x36xf32>
  %s = stablehlo.slice %e [0:20, 0:16, 3:33]
       : (tensor<20x16x36xf32>) -> tensor<20x16x30xf32>
  return %s : tensor<20x16x30xf32>
}
