// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --sdy-propagation-pipeline %s | FileCheck %s

// A distributed.Term's Shardy rule, built from its roles and its kind's base
// signature: parallel axes pass a sharding through, while local, custom and
// custom-terminal axes take none. Shardy finds a rule for the op, so it emits
// no unknown-op warning, which -verify-diagnostics with no expected diagnostic
// checks.

// A sort's batch dimension passes its sharding to the term's result and on to
// the negate.
// CHECK-LABEL: func.func @sort_batch_sharding_crosses
// CHECK: distributed.Term "sort"
// CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>
// CHECK: stablehlo.negate {{.*}}<@mesh, [{}, {"x"}]>
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @sort_batch_sharding_crosses(%a: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> tensor<8x4xi32> {
  %0 = distributed.Term "sort"(%a) roles <([i, j])->([i, j]) {i=8, j=4}> : (tensor<8x4xi32>) -> tensor<8x4xi32>
  %1 = stablehlo.negate %0 : tensor<8x4xi32>
  return %1 : tensor<8x4xi32>
}

// -----

// A sharding on the sorted dimension stays on the input side.
// CHECK-LABEL: func.func @sort_ordered_sharding_stops
// CHECK: distributed.Term "sort"
// CHECK-NOT: {"x"}
// CHECK: return
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @sort_ordered_sharding_stops(%a: tensor<8x4xi32>) -> tensor<8x4xi32> {
  %n = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x4xi32>
  %0 = distributed.Term "sort"(%n) roles <([i, j])->([i, j]) {i=8, j=4}> : (tensor<8x4xi32>) -> tensor<8x4xi32>
  %1 = stablehlo.not %0 : tensor<8x4xi32>
  return %1 : tensor<8x4xi32>
}

// -----

// A stencil's data dimensions are custom-terminal, so its result takes none of
// its data's sharding.
// CHECK-LABEL: func.func @stencil_data_sharding_stops
// CHECK: distributed.Term "stencil"
// CHECK-NOT: {"x"}
// CHECK-NOT: {"y"}
// CHECK: return
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @stencil_data_sharding_stops(%a: tensor<64x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 1} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  %1 = stablehlo.negate %0 : tensor<64x32xf32>
  return %1 : tensor<64x32xf32>
}

// -----

// A batched stencil passes its batch dimension's sharding through to its
// result, while its data dimension's sharding stays on the input side.
// CHECK-LABEL: func.func @stencil_batch_sharding_crosses
// CHECK: distributed.Term "stencil"
// CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>
// CHECK: stablehlo.negate {{.*}}<@mesh, [{}, {"y"}]>
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @stencil_batch_sharding_crosses(%a: tensor<64x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %k: tensor<3xf32>) -> tensor<64x4xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k])->([i, j]) {i=64, j=4, k=3}> params {radius = 1, steps = 1} : (tensor<64x4xf32>, tensor<3xf32>) -> tensor<64x4xf32>
  %1 = stablehlo.negate %0 : tensor<64x4xf32>
  return %1 : tensor<64x4xf32>
}

// -----

// A tridiagonal's batch dimension passes its sharding to the term's result
// and on to the negate.
// CHECK-LABEL: func.func @tridiagonal_batch_sharding_crosses
// CHECK: distributed.Term "tridiagonal"
// CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>
// CHECK: stablehlo.negate {{.*}}<@mesh, [{}, {"x"}]>
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @tridiagonal_batch_sharding_crosses(%b: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}, %d: tensor<8x4xf32>) -> tensor<8x4xf32> {
  %0 = distributed.Term "tridiagonal"(%b, %d, %d, %d) roles <([i, j], [i, j], [i, j], [i, j])->([i, j]) {i=8, j=4}> : (tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x4xf32>
  %1 = stablehlo.negate %0 : tensor<8x4xf32>
  return %1 : tensor<8x4xf32>
}

// -----

// A sharding on a tridiagonal's system dimension stays on the input side.
// CHECK-LABEL: func.func @tridiagonal_system_sharding_stops
// CHECK: distributed.Term "tridiagonal"
// CHECK-NOT: {"x"}
// CHECK: return
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @tridiagonal_system_sharding_stops(%b: tensor<8x4xf32>, %d: tensor<8x4xf32>) -> tensor<8x4xf32> {
  %n = stablehlo.negate %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x4xf32>
  %0 = distributed.Term "tridiagonal"(%n, %d, %d, %d) roles <([i, j], [i, j], [i, j], [i, j])->([i, j]) {i=8, j=4}> : (tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x4xf32>
  %1 = stablehlo.negate %0 : tensor<8x4xf32>
  return %1 : tensor<8x4xf32>
}

// -----

// A sharding on the right-hand side's column dimension, which the diagonals
// don't carry, passes to the result.
// CHECK-LABEL: func.func @tridiagonal_column_sharding_crosses
// CHECK: distributed.Term "tridiagonal"
// CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"y"}]>]>
// CHECK: stablehlo.negate {{.*}}<@mesh, [{}, {}, {"y"}]>
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @tridiagonal_column_sharding_crosses(%b: tensor<8x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"y"}]>}, %d: tensor<8x4xf32>) -> tensor<8x4x2xf32> {
  %0 = distributed.Term "tridiagonal"(%b, %d, %d, %d) roles <([i, j, k], [i, j], [i, j], [i, j])->([i, j, k]) {i=8, j=4, k=2}> : (tensor<8x4x2xf32>, tensor<8x4xf32>, tensor<8x4xf32>, tensor<8x4xf32>) -> tensor<8x4x2xf32>
  %1 = stablehlo.negate %0 : tensor<8x4x2xf32>
  return %1 : tensor<8x4x2xf32>
}
