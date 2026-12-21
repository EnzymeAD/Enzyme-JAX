// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_elementwise(1);transpose_broadcast_in_dim_to_broadcast_in_dim<16>" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefixes=CHECK,SINGLE
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_elementwise(0);transpose_broadcast_in_dim_to_broadcast_in_dim<16>" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefixes=CHECK,ALL

// A contraction unrolled into a sum of products of broadcasts, used both as
// it is and transposed: the transposed use is the sum rebuilt on transposed
// broadcasts, and no transpose is left.
func.func @used_both_ways(%b: tensor<2x3xf64>, %x: tensor<4x3x2xf64>, %y: tensor<4x3x3xf64>) -> (tensor<4x3x3xf64>, tensor<4x3x3xf64>) {
  %b0 = stablehlo.slice %b [0:1, 0:3] : (tensor<2x3xf64>) -> tensor<1x3xf64>
  %x0 = stablehlo.slice %x [0:4, 0:3, 0:1] : (tensor<4x3x2xf64>) -> tensor<4x3x1xf64>
  %bx0 = stablehlo.broadcast_in_dim %x0, dims = [0, 2, 1] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
  %bb0 = stablehlo.broadcast_in_dim %b0, dims = [2, 1] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
  %m0 = stablehlo.multiply %bb0, %bx0 : tensor<4x3x3xf64>
  %b1 = stablehlo.slice %b [1:2, 0:3] : (tensor<2x3xf64>) -> tensor<1x3xf64>
  %x1 = stablehlo.slice %x [0:4, 0:3, 1:2] : (tensor<4x3x2xf64>) -> tensor<4x3x1xf64>
  %bx1 = stablehlo.broadcast_in_dim %x1, dims = [0, 2, 1] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
  %bb1 = stablehlo.broadcast_in_dim %b1, dims = [2, 1] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
  %m1 = stablehlo.multiply %bb1, %bx1 : tensor<4x3x3xf64>
  %s = stablehlo.add %m0, %m1 : tensor<4x3x3xf64>
  %t = stablehlo.transpose %s, dims = [0, 2, 1] : (tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
  %u = stablehlo.multiply %s, %y : tensor<4x3x3xf64>
  return %t, %u : tensor<4x3x3xf64>, tensor<4x3x3xf64>
}

// CHECK-LABEL: func.func @used_both_ways(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<2x3xf64>, %[[V1:[^ ,:)]+]]: tensor<4x3x2xf64>, %[[V2:[^ ,:)]+]]: tensor<4x3x3xf64>) -> (tensor<4x3x3xf64>, tensor<4x3x3xf64>) {
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.slice %[[V0]] [0:1, 0:3] : (tensor<2x3xf64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.slice %[[V1]] [0:4, 0:3, 0:1] : (tensor<4x3x2xf64>) -> tensor<4x3x1xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V4]], dims = [0, 1, 2] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V4]], dims = [0, 2, 1] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V3]], dims = [1, 2] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V3]], dims = [2, 1] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = stablehlo.multiply %[[V7]], %[[V5]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = stablehlo.multiply %[[V8]], %[[V6]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V11:[^ ,:)]+]] = stablehlo.slice %[[V0]] [1:2, 0:3] : (tensor<2x3xf64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[V12:[^ ,:)]+]] = stablehlo.slice %[[V1]] [0:4, 0:3, 1:2] : (tensor<4x3x2xf64>) -> tensor<4x3x1xf64>
// CHECK-NEXT: %[[V13:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V12]], dims = [0, 1, 2] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V14:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V12]], dims = [0, 2, 1] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V15:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V11]], dims = [1, 2] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V16:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V11]], dims = [2, 1] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V17:[^ ,:)]+]] = stablehlo.multiply %[[V15]], %[[V13]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V18:[^ ,:)]+]] = stablehlo.multiply %[[V16]], %[[V14]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V19:[^ ,:)]+]] = stablehlo.add %[[V9]], %[[V17]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V20:[^ ,:)]+]] = stablehlo.add %[[V10]], %[[V18]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V21:[^ ,:)]+]] = stablehlo.multiply %[[V20]], %[[V2]] : tensor<4x3x3xf64>
// CHECK-NEXT: return %[[V19]], %[[V21]] : tensor<4x3x3xf64>, tensor<4x3x3xf64>
// CHECK-NEXT: }

// A leaf that is not a broadcast would be a transposed copy: the transpose
// stays where the sum is used twice, unless all elementwise ops are transposed.
func.func @data_leaf(%y: tensor<4x3x3xf64>, %z: tensor<4x3x3xf64>) -> (tensor<4x3x3xf64>, tensor<4x3x3xf64>) {
  %two = stablehlo.constant dense<2.0> : tensor<4x3x3xf64>
  %s = stablehlo.multiply %y, %two : tensor<4x3x3xf64>
  %t = stablehlo.transpose %s, dims = [0, 2, 1] : (tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
  %u = stablehlo.multiply %s, %z : tensor<4x3x3xf64>
  return %t, %u : tensor<4x3x3xf64>, tensor<4x3x3xf64>
}

// SINGLE-LABEL: func.func @data_leaf(
// SINGLE-SAME: %[[V0:[^ ,:)]+]]: tensor<4x3x3xf64>, %[[V1:[^ ,:)]+]]: tensor<4x3x3xf64>) -> (tensor<4x3x3xf64>, tensor<4x3x3xf64>) {
// SINGLE-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<4x3x3xf64>
// SINGLE-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.multiply %[[V0]], %[[V2]] : tensor<4x3x3xf64>
// SINGLE-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.transpose %[[V3]], dims = [0, 2, 1] : (tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
// SINGLE-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.multiply %[[V3]], %[[V1]] : tensor<4x3x3xf64>
// SINGLE-NEXT: return %[[V4]], %[[V5]] : tensor<4x3x3xf64>, tensor<4x3x3xf64>
// SINGLE-NEXT: }

// ALL-LABEL: func.func @data_leaf(
// ALL-SAME: %[[V0:[^ ,:)]+]]: tensor<4x3x3xf64>, %[[V1:[^ ,:)]+]]: tensor<4x3x3xf64>) -> (tensor<4x3x3xf64>, tensor<4x3x3xf64>) {
// ALL-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<4x3x3xf64>
// ALL-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.transpose %[[V0]], dims = [0, 2, 1] : (tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
// ALL-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.transpose %[[V2]], dims = [0, 2, 1] : (tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
// ALL-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.multiply %[[V0]], %[[V2]] : tensor<4x3x3xf64>
// ALL-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.multiply %[[V3]], %[[V4]] : tensor<4x3x3xf64>
// ALL-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.multiply %[[V5]], %[[V1]] : tensor<4x3x3xf64>
// ALL-NEXT: return %[[V6]], %[[V7]] : tensor<4x3x3xf64>, tensor<4x3x3xf64>
// ALL-NEXT: }

// Every level of %x3 is read twice by the next, and both %x3 and %x2 are
// transposed: each op is rebuilt once, not once per path or per transpose.
func.func @shared_levels(%a: tensor<4xf64>, %c: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>) {
  %two = stablehlo.constant dense<2.0> : tensor<4x5xf64>
  %b = stablehlo.broadcast_in_dim %c, dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
  %x0 = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
  %m1 = stablehlo.multiply %x0, %b : tensor<4x5xf64>
  %x1 = stablehlo.add %m1, %x0 : tensor<4x5xf64>
  %m2 = stablehlo.multiply %x1, %two : tensor<4x5xf64>
  %x2 = stablehlo.add %m2, %x1 : tensor<4x5xf64>
  %m3 = stablehlo.multiply %x2, %b : tensor<4x5xf64>
  %x3 = stablehlo.add %m3, %x2 : tensor<4x5xf64>
  %t = stablehlo.transpose %x3, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
  %s = stablehlo.subtract %x3, %x2 : tensor<4x5xf64>
  %u = stablehlo.transpose %x2, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
  return %s, %t, %u : tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
}

// CHECK-LABEL: func.func @shared_levels(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<4xf64>, %[[V1:[^ ,:)]+]]: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>) {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<5x4xf64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<4x5xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = stablehlo.multiply %[[V6]], %[[V4]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = stablehlo.multiply %[[V7]], %[[V5]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = stablehlo.add %[[V8]], %[[V6]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V11:[^ ,:)]+]] = stablehlo.add %[[V9]], %[[V7]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V12:[^ ,:)]+]] = stablehlo.multiply %[[V10]], %[[V2]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V13:[^ ,:)]+]] = stablehlo.multiply %[[V11]], %[[V3]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V14:[^ ,:)]+]] = stablehlo.add %[[V12]], %[[V10]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V15:[^ ,:)]+]] = stablehlo.add %[[V13]], %[[V11]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V16:[^ ,:)]+]] = stablehlo.multiply %[[V14]], %[[V4]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V17:[^ ,:)]+]] = stablehlo.multiply %[[V15]], %[[V5]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V18:[^ ,:)]+]] = stablehlo.add %[[V16]], %[[V14]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V19:[^ ,:)]+]] = stablehlo.add %[[V17]], %[[V15]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V20:[^ ,:)]+]] = stablehlo.subtract %[[V19]], %[[V15]] : tensor<4x5xf64>
// CHECK-NEXT: return %[[V20]], %[[V18]], %[[V14]] : tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
// CHECK-NEXT: }

// The values are defined in a block that dominates their transposes.
func.func @across_blocks(%a: tensor<4xf64>, %c: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>) {
  %x = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
  %y = stablehlo.broadcast_in_dim %c, dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
  %m = stablehlo.multiply %x, %y : tensor<4x5xf64>
  %s = stablehlo.add %m, %x : tensor<4x5xf64>
  cf.br ^bb1
^bb1:
  %d = stablehlo.subtract %s, %m : tensor<4x5xf64>
  %t = stablehlo.transpose %s, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
  %u = stablehlo.transpose %m, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
  return %d, %t, %u : tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
}

// CHECK-LABEL: func.func @across_blocks(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<4xf64>, %[[V1:[^ ,:)]+]]: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>) {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.multiply %[[V2]], %[[V4]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.multiply %[[V3]], %[[V5]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = stablehlo.add %[[V6]], %[[V2]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = stablehlo.add %[[V7]], %[[V3]] : tensor<4x5xf64>
// CHECK-NEXT: cf.br ^bb1
// CHECK-NEXT: ^bb1:
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = stablehlo.subtract %[[V9]], %[[V7]] : tensor<4x5xf64>
// CHECK-NEXT: return %[[V10]], %[[V8]], %[[V6]] : tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
// CHECK-NEXT: }

// The values are defined outside of the region that transposes them.
func.func @nested_region(%p: tensor<i1>, %a: tensor<4xf64>, %c: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<5x4xf64>) {
  %x = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
  %y = stablehlo.broadcast_in_dim %c, dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
  %m = stablehlo.multiply %x, %y : tensor<4x5xf64>
  %r = "stablehlo.if"(%p) ({
    %t = stablehlo.transpose %m, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
    stablehlo.return %t : tensor<5x4xf64>
  }, {
    %s = stablehlo.add %m, %x : tensor<4x5xf64>
    %t = stablehlo.transpose %s, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
    %n = stablehlo.transpose %m, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
    %q = stablehlo.subtract %t, %n : tensor<5x4xf64>
    stablehlo.return %q : tensor<5x4xf64>
  }) : (tensor<i1>) -> tensor<5x4xf64>
  return %m, %r : tensor<4x5xf64>, tensor<5x4xf64>
}

// CHECK-LABEL: func.func @nested_region(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<i1>, %[[V1:[^ ,:)]+]]: tensor<4xf64>, %[[V2:[^ ,:)]+]]: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<5x4xf64>) {
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V2]], dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V2]], dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = stablehlo.multiply %[[V3]], %[[V6]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = stablehlo.multiply %[[V4]], %[[V7]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = "stablehlo.if"(%[[V0]]) ({
// CHECK-NEXT: stablehlo.return %[[V8]] : tensor<5x4xf64>
// CHECK-NEXT: }, {
// CHECK-NEXT: %[[V11:[^ ,:)]+]] = stablehlo.add %[[V8]], %[[V5]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V12:[^ ,:)]+]] = stablehlo.subtract %[[V11]], %[[V8]] : tensor<5x4xf64>
// CHECK-NEXT: stablehlo.return %[[V12]] : tensor<5x4xf64>
// CHECK-NEXT: }) : (tensor<i1>) -> tensor<5x4xf64>
// CHECK-NEXT: return %[[V9]], %[[V10]] : tensor<4x5xf64>, tensor<5x4xf64>
// CHECK-NEXT: }

// Comparisons of the same operands in different directions are not merged.
func.func @properties(%a: tensor<4xf64>, %c: tensor<5xf64>) -> (tensor<4x5xi1>, tensor<4x5xi1>, tensor<5x4xi1>, tensor<5x4xi1>) {
  %x = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
  %y = stablehlo.broadcast_in_dim %c, dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
  %lt = stablehlo.compare LT, %x, %y : (tensor<4x5xf64>, tensor<4x5xf64>) -> tensor<4x5xi1>
  %gt = stablehlo.compare GT, %x, %y : (tensor<4x5xf64>, tensor<4x5xf64>) -> tensor<4x5xi1>
  %t = stablehlo.transpose %lt, dims = [1, 0] : (tensor<4x5xi1>) -> tensor<5x4xi1>
  %u = stablehlo.transpose %gt, dims = [1, 0] : (tensor<4x5xi1>) -> tensor<5x4xi1>
  return %lt, %gt, %t, %u : tensor<4x5xi1>, tensor<4x5xi1>, tensor<5x4xi1>, tensor<5x4xi1>
}

// CHECK-LABEL: func.func @properties(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<4xf64>, %[[V1:[^ ,:)]+]]: tensor<5xf64>) -> (tensor<4x5xi1>, tensor<4x5xi1>, tensor<5x4xi1>, tensor<5x4xi1>) {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.compare LT, %[[V2]], %[[V4]] : (tensor<5x4xf64>, tensor<5x4xf64>) -> tensor<5x4xi1>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.compare LT, %[[V3]], %[[V5]] : (tensor<4x5xf64>, tensor<4x5xf64>) -> tensor<4x5xi1>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = stablehlo.compare GT, %[[V2]], %[[V4]] : (tensor<5x4xf64>, tensor<5x4xf64>) -> tensor<5x4xi1>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = stablehlo.compare GT, %[[V3]], %[[V5]] : (tensor<4x5xf64>, tensor<4x5xf64>) -> tensor<4x5xi1>
// CHECK-NEXT: return %[[V7]], %[[V9]], %[[V6]], %[[V8]] : tensor<4x5xi1>, tensor<4x5xi1>, tensor<5x4xi1>, tensor<5x4xi1>
// CHECK-NEXT: }

// Neither are ops with different discardable attributes.
func.func @discardable_attributes(%a: tensor<4xf64>, %c: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>) {
  %x = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
  %y = stablehlo.broadcast_in_dim %c, dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
  %m = stablehlo.multiply %x, %y {test.tag = "a"} : tensor<4x5xf64>
  %n = stablehlo.multiply %x, %y {test.tag = "b"} : tensor<4x5xf64>
  %t = stablehlo.transpose %m, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
  %u = stablehlo.transpose %n, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
  return %m, %n, %t, %u : tensor<4x5xf64>, tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
}

// CHECK-LABEL: func.func @discardable_attributes(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<4xf64>, %[[V1:[^ ,:)]+]]: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>) {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.multiply %[[V2]], %[[V4]] {test.tag = "a"} : tensor<5x4xf64>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.multiply %[[V3]], %[[V5]] {test.tag = "a"} : tensor<4x5xf64>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = stablehlo.multiply %[[V2]], %[[V4]] {test.tag = "b"} : tensor<5x4xf64>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = stablehlo.multiply %[[V3]], %[[V5]] {test.tag = "b"} : tensor<4x5xf64>
// CHECK-NEXT: return %[[V7]], %[[V9]], %[[V6]], %[[V8]] : tensor<4x5xf64>, tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
// CHECK-NEXT: }

func.func @only_splats() -> (tensor<4x5xf64>, tensor<5x4xf64>) {
  %two = stablehlo.constant dense<2.0> : tensor<4x5xf64>
  %three = stablehlo.constant dense<3.0> : tensor<4x5xf64>
  %s = stablehlo.atan2 %two, %three : tensor<4x5xf64>
  %t = stablehlo.transpose %s, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
  return %s, %t : tensor<4x5xf64>, tensor<5x4xf64>
}

// CHECK-LABEL: func.func @only_splats(
// CHECK-SAME: ) -> (tensor<4x5xf64>, tensor<5x4xf64>) {
// CHECK-NEXT: %[[V0:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<5x4xf64>
// CHECK-NEXT: %[[V1:[^ ,:)]+]] = stablehlo.constant dense<3.000000e+00> : tensor<5x4xf64>
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<4x5xf64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.constant dense<3.000000e+00> : tensor<4x5xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.atan2 %[[V0]], %[[V1]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.atan2 %[[V2]], %[[V3]] : tensor<4x5xf64>
// CHECK-NEXT: return %[[V5]], %[[V4]] : tensor<4x5xf64>, tensor<5x4xf64>
// CHECK-NEXT: }

// %s is its own transpose.
func.func @self_transpose(%a: tensor<f64>) -> (tensor<4x4xf64>, tensor<4x4xf64>) {
  %two = stablehlo.constant dense<2.0> : tensor<4x4xf64>
  %x = stablehlo.broadcast_in_dim %a, dims = [] : (tensor<f64>) -> tensor<4x4xf64>
  %s = stablehlo.atan2 %x, %two : tensor<4x4xf64>
  %t = stablehlo.transpose %s, dims = [1, 0] : (tensor<4x4xf64>) -> tensor<4x4xf64>
  return %s, %t : tensor<4x4xf64>, tensor<4x4xf64>
}

// CHECK-LABEL: func.func @self_transpose(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<f64>) -> (tensor<4x4xf64>, tensor<4x4xf64>) {
// CHECK-NEXT: %[[V1:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<4x4xf64>
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [] : (tensor<f64>) -> tensor<4x4xf64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.atan2 %[[V2]], %[[V1]] : tensor<4x4xf64>
// CHECK-NEXT: return %[[V3]], %[[V3]] : tensor<4x4xf64>, tensor<4x4xf64>
// CHECK-NEXT: }

// %n equals the transpose of %m but is defined after its use.
func.func @defined_after_use(%a: tensor<4xf64>, %c: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>) {
  %x = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
  %y = stablehlo.broadcast_in_dim %c, dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
  %m = stablehlo.multiply %x, %y : tensor<4x5xf64>
  %t = stablehlo.transpose %m, dims = [1, 0] : (tensor<4x5xf64>) -> tensor<5x4xf64>
  %e = stablehlo.exponential %t : tensor<5x4xf64>
  %xt = stablehlo.broadcast_in_dim %a, dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
  %yt = stablehlo.broadcast_in_dim %c, dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
  %n = stablehlo.multiply %xt, %yt : tensor<5x4xf64>
  return %m, %e, %n : tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
}

// CHECK-LABEL: func.func @defined_after_use(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<4xf64>, %[[V1:[^ ,:)]+]]: tensor<5xf64>) -> (tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>) {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.multiply %[[V2]], %[[V4]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.multiply %[[V3]], %[[V5]] : tensor<4x5xf64>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = stablehlo.exponential %[[V6]] : tensor<5x4xf64>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[V11:[^ ,:)]+]] = stablehlo.multiply %[[V9]], %[[V10]] : tensor<5x4xf64>
// CHECK-NEXT: return %[[V7]], %[[V8]], %[[V11]] : tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
// CHECK-NEXT: }
