// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=reshape_elementwise(1);cse_reshape max-iterations=2" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// Every level is read by the next one and, reshaped, by the concatenate. The
// reshapes move up the whole chain in one iteration over the function; the second
// iteration only finds that nothing is left to do.

// CHECK-LABEL: func.func @chain(
// CHECK-COUNT-5: stablehlo.multiply %{{.*}} : tensor<1x4xf64>
// CHECK-NOT: stablehlo.multiply
// CHECK: stablehlo.concatenate
func.func @chain(%x0: tensor<4xf64>, %c: tensor<4xf64>) -> tensor<6x4xf64> {
  %x1 = stablehlo.multiply %x0, %c : tensor<4xf64>
  %x2 = stablehlo.multiply %x1, %c : tensor<4xf64>
  %x3 = stablehlo.multiply %x2, %c : tensor<4xf64>
  %x4 = stablehlo.multiply %x3, %c : tensor<4xf64>
  %x5 = stablehlo.multiply %x4, %c : tensor<4xf64>
  %r0 = stablehlo.reshape %x0 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r1 = stablehlo.reshape %x1 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r2 = stablehlo.reshape %x2 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r3 = stablehlo.reshape %x3 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r4 = stablehlo.reshape %x4 : (tensor<4xf64>) -> tensor<1x4xf64>
  %r5 = stablehlo.reshape %x5 : (tensor<4xf64>) -> tensor<1x4xf64>
  %res = stablehlo.concatenate %r0, %r1, %r2, %r3, %r4, %r5, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<6x4xf64>
  return %res : tensor<6x4xf64>
}

// An elementwise op whose only users are reshapes to one shape up to unit
// dimensions moves to that shape, which its other reshapes then reshape, when
// its leaves are reshapes, broadcasts or constants, one of them a reshape.
// CHECK-LABEL: func.func @sibling_reshape_users(
// CHECK-SAME: %[[A:.+]]: tensor<1x12xf32>, %[[S:.+]]: tensor<1xf32>)
// CHECK-NOT: stablehlo.add {{.+}} : tensor<3x4xf32>
// CHECK: stablehlo.add
// CHECK-NOT: stablehlo.add
func.func @sibling_reshape_users(%a: tensor<1x12xf32>, %s: tensor<1xf32>) -> (tensor<12xf32>, tensor<1x12xf32>) {
  %a_blk = stablehlo.reshape %a : (tensor<1x12xf32>) -> tensor<3x4xf32>
  %s_bcast = stablehlo.broadcast_in_dim %s, dims = [0] : (tensor<1xf32>) -> tensor<3x4xf32>
  %sum = stablehlo.add %a_blk, %s_bcast : tensor<3x4xf32>
  %r1 = stablehlo.reshape %sum : (tensor<3x4xf32>) -> tensor<12xf32>
  %r2 = stablehlo.reshape %sum : (tensor<3x4xf32>) -> tensor<1x12xf32>
  return %r1, %r2 : tensor<12xf32>, tensor<1x12xf32>
}

// Negative test: with sibling reshape users and unreshaped leaves, rewriting
// would introduce fresh reshapes on the leaves without eliminating the sibling
// reshapes.
// CHECK-LABEL: func.func @sibling_reshape_users_unreshaped_leaves(
// CHECK-SAME: %[[A:.+]]: tensor<3x4xf32>, %[[B:.+]]: tensor<3x4xf32>)
// CHECK-NEXT: %[[SUM:.+]] = stablehlo.add %[[A]], %[[B]] : tensor<3x4xf32>
// CHECK-NEXT: %[[R1:.+]] = stablehlo.reshape %[[SUM]] : (tensor<3x4xf32>) -> tensor<12xf32>
// CHECK-NEXT: %[[R2:.+]] = stablehlo.reshape %[[SUM]] : (tensor<3x4xf32>) -> tensor<1x12xf32>
// CHECK-NEXT: return %[[R1]], %[[R2]]
func.func @sibling_reshape_users_unreshaped_leaves(%a: tensor<3x4xf32>, %b: tensor<3x4xf32>) -> (tensor<12xf32>, tensor<1x12xf32>) {
  %sum = stablehlo.add %a, %b : tensor<3x4xf32>
  %r1 = stablehlo.reshape %sum : (tensor<3x4xf32>) -> tensor<12xf32>
  %r2 = stablehlo.reshape %sum : (tensor<3x4xf32>) -> tensor<1x12xf32>
  return %r1, %r2 : tensor<12xf32>, tensor<1x12xf32>
}

// Negative test: with sibling reshape users and broadcast-only leaves (no
// reshape leaf), keep the elementwise op in its broadcast shape.
// CHECK-LABEL: func.func @sibling_reshape_users_broadcast_leaves(
// CHECK-SAME: %[[A:.+]]: tensor<3xf32>, %[[B:.+]]: tensor<3xf32>)
// CHECK: stablehlo.add {{.+}} : tensor<3x4xf32>
func.func @sibling_reshape_users_broadcast_leaves(%a: tensor<3xf32>, %b: tensor<3xf32>) -> (tensor<12xf32>, tensor<1x12xf32>) {
  %ba = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<3xf32>) -> tensor<3x4xf32>
  %bb = stablehlo.broadcast_in_dim %b, dims = [0] : (tensor<3xf32>) -> tensor<3x4xf32>
  %sum = stablehlo.add %ba, %bb : tensor<3x4xf32>
  %r1 = stablehlo.reshape %sum : (tensor<3x4xf32>) -> tensor<12xf32>
  %r2 = stablehlo.reshape %sum : (tensor<3x4xf32>) -> tensor<1x12xf32>
  return %r1, %r2 : tensor<12xf32>, tensor<1x12xf32>
}

// Negative test: sibling reshapes that only add or remove unit dimensions
// without changing the non-unit shape do not trigger multi-user rewriting.
// CHECK-LABEL: func.func @sibling_reshape_users_unit_dims_only(
// CHECK-SAME: %[[A:.+]]: tensor<1x12xf32>, %[[S:.+]]: tensor<1xf32>)
// CHECK: stablehlo.add {{.+}} : tensor<12x1x1xf32>
func.func @sibling_reshape_users_unit_dims_only(%a: tensor<1x12xf32>, %s: tensor<1xf32>) -> (tensor<12xf32>, tensor<12x1x1x1xf32>) {
  %a_blk = stablehlo.reshape %a : (tensor<1x12xf32>) -> tensor<12x1x1xf32>
  %s_bcast = stablehlo.broadcast_in_dim %s, dims = [0] : (tensor<1xf32>) -> tensor<12x1x1xf32>
  %sum = stablehlo.add %a_blk, %s_bcast : tensor<12x1x1xf32>
  %r1 = stablehlo.reshape %sum : (tensor<12x1x1xf32>) -> tensor<12xf32>
  %r2 = stablehlo.reshape %sum : (tensor<12x1x1xf32>) -> tensor<12x1x1x1xf32>
  return %r1, %r2 : tensor<12xf32>, tensor<12x1x1x1xf32>
}

// Negative test: a non-reshape sibling user prevents rewriting under
// onlySingleUser so the elementwise op is not duplicated.
// CHECK-LABEL: func.func @non_reshape_sibling_user(
// CHECK-SAME: %[[A:.+]]: tensor<1x12xf32>, %[[B:.+]]: tensor<1x12xf32>)
// CHECK: stablehlo.add {{.+}} : tensor<3x4xf32>
func.func @non_reshape_sibling_user(%a: tensor<1x12xf32>, %b: tensor<1x12xf32>) -> (tensor<12xf32>, tensor<3x4xf32>) {
  %a_blk = stablehlo.reshape %a : (tensor<1x12xf32>) -> tensor<3x4xf32>
  %b_blk = stablehlo.reshape %b : (tensor<1x12xf32>) -> tensor<3x4xf32>
  %sum = stablehlo.add %a_blk, %b_blk : tensor<3x4xf32>
  %r = stablehlo.reshape %sum : (tensor<3x4xf32>) -> tensor<12xf32>
  return %r, %sum : tensor<12xf32>, tensor<3x4xf32>
}
