// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=slice_rotate" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// Pre-slice unsharded dim 0 to the candidates' bounding box [8:12], while
// leaving sharded dim 1 at full extent [0:128] so no cross-device slice is
// inserted before the rotation.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @preslice_unsharded_keep_sharded(%arg0: tensor<20x128x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>) {
  %s0 = stablehlo.slice %arg0 [8:12, 5:117, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<20x128x112xf32>) -> tensor<4x112x112xf32>
  %s1 = stablehlo.slice %arg0 [8:12, 6:118, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<20x128x112xf32>) -> tensor<4x112x112xf32>
  %r0 = "enzymexla.rotate"(%s0) <{amount = 1 : i32, dimension = 2 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x112x112xf32>
  %r1 = "enzymexla.rotate"(%s1) <{amount = 1 : i32, dimension = 2 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x112x112xf32>
  return %r0, %r1 : tensor<4x112x112xf32>, tensor<4x112x112xf32>
}

// CHECK-LABEL: func.func @preslice_unsharded_keep_sharded
// CHECK: %[[PRE:.+]] = stablehlo.slice %arg0 [8:12, 0:128, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<20x128x112xf32>) -> tensor<4x128x112xf32>
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%[[PRE]]) <{amount = 1 : i32, dimension = 2 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> tensor<4x128x112xf32>
// CHECK-DAG: %[[O0:.+]] = stablehlo.slice %[[ROT]] [0:4, 5:117, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> tensor<4x112x112xf32>
// CHECK-DAG: %[[O1:.+]] = stablehlo.slice %[[ROT]] [0:4, 6:118, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> tensor<4x112x112xf32>
// CHECK: return %[[O0]], %[[O1]]

// -----

// Non-unit strides on a pre-sliced non-rotated dim are preserved cleanly.
func.func @preslice_strided(%arg0: tensor<12x16xf32>) -> (tensor<3x16xf32>, tensor<3x16xf32>) {
  %s0 = stablehlo.slice %arg0 [2:8:2, 0:16] : (tensor<12x16xf32>) -> tensor<3x16xf32>
  %s1 = stablehlo.slice %arg0 [4:10:2, 0:16] : (tensor<12x16xf32>) -> tensor<3x16xf32>
  %r0 = "enzymexla.rotate"(%s0) <{amount = 3 : i32, dimension = 1 : i32}> : (tensor<3x16xf32>) -> tensor<3x16xf32>
  %r1 = "enzymexla.rotate"(%s1) <{amount = 3 : i32, dimension = 1 : i32}> : (tensor<3x16xf32>) -> tensor<3x16xf32>
  return %r0, %r1 : tensor<3x16xf32>, tensor<3x16xf32>
}

// CHECK-LABEL: func.func @preslice_strided
// CHECK: %[[PRE:.+]] = stablehlo.slice %arg0 [2:10, 0:16] : (tensor<12x16xf32>) -> tensor<8x16xf32>
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%[[PRE]]) <{amount = 3 : i32, dimension = 1 : i32}> : (tensor<8x16xf32>) -> tensor<8x16xf32>
// CHECK-DAG: %[[O0:.+]] = stablehlo.slice %[[ROT]] [0:6:2, 0:16] : (tensor<8x16xf32>) -> tensor<3x16xf32>
// CHECK-DAG: %[[O1:.+]] = stablehlo.slice %[[ROT]] [2:8:2, 0:16] : (tensor<8x16xf32>) -> tensor<3x16xf32>
// CHECK: return %[[O0]], %[[O1]]

// -----

// When one candidate spans the full pre-sliced bounding box, reuse the rotated
// pre-slice directly without emitting a redundant identity slice.
func.func @preslice_identity_elides_postslice(%arg0: tensor<10x16xf32>) -> (tensor<4x16xf32>, tensor<2x16xf32>) {
  %s0 = stablehlo.slice %arg0 [2:6, 0:16] : (tensor<10x16xf32>) -> tensor<4x16xf32>
  %s1 = stablehlo.slice %arg0 [3:5, 0:16] : (tensor<10x16xf32>) -> tensor<2x16xf32>
  %r0 = "enzymexla.rotate"(%s0) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<4x16xf32>) -> tensor<4x16xf32>
  %r1 = "enzymexla.rotate"(%s1) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<2x16xf32>) -> tensor<2x16xf32>
  return %r0, %r1 : tensor<4x16xf32>, tensor<2x16xf32>
}

// CHECK-LABEL: func.func @preslice_identity_elides_postslice
// CHECK: %[[PRE:.+]] = stablehlo.slice %arg0 [2:6, 0:16] : (tensor<10x16xf32>) -> tensor<4x16xf32>
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%[[PRE]]) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<4x16xf32>) -> tensor<4x16xf32>
// CHECK: %[[O1:.+]] = stablehlo.slice %[[ROT]] [1:3, 0:16] : (tensor<4x16xf32>) -> tensor<2x16xf32>
// CHECK: return %[[ROT]], %[[O1]]

// -----

// When a direct rotate of the full base operand is present, rotate the full
// base without pre-slicing.
func.func @no_preslice_when_direct_rotate(%arg0: tensor<10x16xf32>) -> (tensor<10x16xf32>, tensor<4x16xf32>) {
  %r0 = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<10x16xf32>) -> tensor<10x16xf32>
  %s1 = stablehlo.slice %arg0 [2:6, 0:16] : (tensor<10x16xf32>) -> tensor<4x16xf32>
  %r1 = "enzymexla.rotate"(%s1) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<4x16xf32>) -> tensor<4x16xf32>
  return %r0, %r1 : tensor<10x16xf32>, tensor<4x16xf32>
}

// CHECK-LABEL: func.func @no_preslice_when_direct_rotate
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<10x16xf32>) -> tensor<10x16xf32>
// CHECK: %[[O1:.+]] = stablehlo.slice %[[ROT]] [2:6, 0:16] : (tensor<10x16xf32>) -> tensor<4x16xf32>
// CHECK: return %[[ROT]], %[[O1]]
