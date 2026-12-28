// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=wrap_slices_to_rotate" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// Multiple full-width slice users of an enzymexla.wrap become rotations (and
// the zero-shift slice folds directly to the operand), eliminating the wrap.
// CHECK-LABEL: func.func @wrap_full_width_slices_to_rotates
func.func @wrap_full_width_slices_to_rotates(%arg0: tensor<16x32xf32>)
    -> (tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>) {
  // CHECK-NOT: enzymexla.wrap
  // CHECK: %[[R0:.*]] = "enzymexla.rotate"(%arg0) <{amount = 31 : i32, dimension = 1 : i32}> : (tensor<16x32xf32>) -> tensor<16x32xf32>
  // CHECK: %[[R1:.*]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<16x32xf32>) -> tensor<16x32xf32>
  // CHECK-NEXT: return %[[R0]], %arg0, %[[R1]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 1 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       : (tensor<16x32xf32>) -> tensor<16x40xf32>
  %s0 = stablehlo.slice %w [0:16, 3:35] : (tensor<16x40xf32>) -> tensor<16x32xf32>
  %s1 = stablehlo.slice %w [0:16, 4:36] : (tensor<16x40xf32>) -> tensor<16x32xf32>
  %s2 = stablehlo.slice %w [0:16, 5:37] : (tensor<16x40xf32>) -> tensor<16x32xf32>
  return %s0, %s1, %s2 : tensor<16x32xf32>, tensor<16x32xf32>, tensor<16x32xf32>
}

// -----

// Slices that also narrow or stride orthogonal dimensions pre-slice the
// operand before rotating, and zero-shift slices rebase directly onto the
// operand.
// CHECK-LABEL: func.func @wrap_slices_with_non_wrap_slice
func.func @wrap_slices_with_non_wrap_slice(%arg0: tensor<20x16x32xf32>)
    -> (tensor<4x6x32xf32>, tensor<4x12x32xf32>) {
  // CHECK-NOT: enzymexla.wrap
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [4:8, 2:14:2, 0:32] : (tensor<20x16x32xf32>) -> tensor<4x6x32xf32>
  // CHECK: %[[ROT:.*]] = "enzymexla.rotate"(%[[PRE]]) <{amount = 30 : i32, dimension = 2 : i32}> : (tensor<4x6x32xf32>) -> tensor<4x6x32xf32>
  // CHECK: %[[S1:.*]] = stablehlo.slice %arg0 [5:9, 2:14, 0:32] : (tensor<20x16x32xf32>) -> tensor<4x12x32xf32>
  // CHECK-NEXT: return %[[ROT]], %[[S1]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  %s0 = stablehlo.slice %w [4:8, 2:14:2, 2:34] : (tensor<20x16x40xf32>) -> tensor<4x6x32xf32>
  %s1 = stablehlo.slice %w [5:9, 2:14, 4:36] : (tensor<20x16x40xf32>) -> tensor<4x12x32xf32>
  return %s0, %s1 : tensor<4x6x32xf32>, tensor<4x12x32xf32>
}

// -----

// Preserves sdy.sharding on the pre-slice, generated rotations, and zero-shift
// slices (keeping a sharding-carrying identity slice when shardings differ).
sdy.mesh @mesh = <["y"=2, "x"=2]>
// CHECK-LABEL: func.func @wrap_slices_preserves_sharding
func.func @wrap_slices_preserves_sharding(
    %arg0: tensor<20x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x12x32xf32>, tensor<20x16x32xf32>) {
  // CHECK-NOT: enzymexla.wrap
  // CHECK: %[[PRE:.*]] = stablehlo.slice %arg0 [4:8, 2:14, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<20x16x32xf32>) -> tensor<4x12x32xf32>
  // CHECK: %[[ROT:.*]] = "enzymexla.rotate"(%[[PRE]]) <{amount = 1 : i32, dimension = 2 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x12x32xf32>) -> tensor<4x12x32xf32>
  // CHECK: %[[ID:.*]] = stablehlo.slice %arg0 [0:20, 0:16, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"x"}]>]>} : (tensor<20x16x32xf32>) -> tensor<20x16x32xf32>
  // CHECK-NEXT: return %[[ROT]], %[[ID]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 2 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<20x16x32xf32>) -> tensor<20x16x40xf32>
  %s0 = stablehlo.slice %w [4:8, 2:14, 5:37]
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
       : (tensor<20x16x40xf32>) -> tensor<4x12x32xf32>
  %s1 = stablehlo.slice %w [0:20, 0:16, 4:36]
       {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"x"}]>]>}
       : (tensor<20x16x40xf32>) -> tensor<20x16x32xf32>
  return %s0, %s1 : tensor<4x12x32xf32>, tensor<20x16x32xf32>
}

// -----

// Leave the wrap alone if any slice user is not full-width along wrapDim.
// CHECK-LABEL: func.func @keep_wrap_with_narrow_slice
func.func @keep_wrap_with_narrow_slice(%arg0: tensor<16x32xf32>)
    -> (tensor<16x32xf32>, tensor<16x30xf32>) {
  // CHECK: %[[W:.*]] = "enzymexla.wrap"(%arg0) <{dimension = 1 : i64, lhs = 4 : i64, rhs = 4 : i64}> : (tensor<16x32xf32>) -> tensor<16x40xf32>
  // CHECK-NOT: enzymexla.rotate
  // CHECK: %[[S0:.*]] = stablehlo.slice %[[W]] [0:16, 5:37]
  // CHECK: %[[S1:.*]] = stablehlo.slice %[[W]] [0:16, 4:34]
  // CHECK-NEXT: return %[[S0]], %[[S1]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 1 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       : (tensor<16x32xf32>) -> tensor<16x40xf32>
  %s0 = stablehlo.slice %w [0:16, 5:37] : (tensor<16x40xf32>) -> tensor<16x32xf32>
  %s1 = stablehlo.slice %w [0:16, 4:34] : (tensor<16x40xf32>) -> tensor<16x30xf32>
  return %s0, %s1 : tensor<16x32xf32>, tensor<16x30xf32>
}

// -----

// Leave the wrap alone if any user is not a slice.
// CHECK-LABEL: func.func @keep_wrap_with_non_slice_user
func.func @keep_wrap_with_non_slice_user(%arg0: tensor<16x32xf32>)
    -> (tensor<16x32xf32>, tensor<16x40xf32>) {
  // CHECK: %[[W:.*]] = "enzymexla.wrap"(%arg0) <{dimension = 1 : i64, lhs = 4 : i64, rhs = 4 : i64}> : (tensor<16x32xf32>) -> tensor<16x40xf32>
  // CHECK-NOT: enzymexla.rotate
  // CHECK: %[[S0:.*]] = stablehlo.slice %[[W]] [0:16, 5:37]
  // CHECK-NEXT: return %[[S0]], %[[W]]
  %w = "enzymexla.wrap"(%arg0) <{dimension = 1 : i64, lhs = 4 : i64, rhs = 4 : i64}>
       : (tensor<16x32xf32>) -> tensor<16x40xf32>
  %s0 = stablehlo.slice %w [0:16, 5:37] : (tensor<16x40xf32>) -> tensor<16x32xf32>
  return %s0, %w : tensor<16x32xf32>, tensor<16x40xf32>
}
