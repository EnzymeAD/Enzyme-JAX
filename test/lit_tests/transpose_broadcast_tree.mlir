// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_elementwise(1);transpose_broadcast_in_dim_to_broadcast_in_dim<16>" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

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
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V4]], dims = [0, 2, 1] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V4]], dims = [0, 1, 2] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V3]], dims = [2, 1] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V8:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V3]], dims = [1, 2] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V9:[^ ,:)]+]] = stablehlo.multiply %[[V7]], %[[V5]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V10:[^ ,:)]+]] = stablehlo.multiply %[[V8]], %[[V6]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V11:[^ ,:)]+]] = stablehlo.slice %[[V0]] [1:2, 0:3] : (tensor<2x3xf64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[V12:[^ ,:)]+]] = stablehlo.slice %[[V1]] [0:4, 0:3, 1:2] : (tensor<4x3x2xf64>) -> tensor<4x3x1xf64>
// CHECK-NEXT: %[[V13:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V12]], dims = [0, 2, 1] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V14:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V12]], dims = [0, 1, 2] : (tensor<4x3x1xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V15:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V11]], dims = [2, 1] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V16:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[V11]], dims = [1, 2] : (tensor<1x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V17:[^ ,:)]+]] = stablehlo.multiply %[[V15]], %[[V13]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V18:[^ ,:)]+]] = stablehlo.multiply %[[V16]], %[[V14]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V19:[^ ,:)]+]] = stablehlo.add %[[V9]], %[[V17]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V20:[^ ,:)]+]] = stablehlo.add %[[V10]], %[[V18]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V21:[^ ,:)]+]] = stablehlo.multiply %[[V19]], %[[V2]] : tensor<4x3x3xf64>
// CHECK-NEXT: return %[[V20]], %[[V21]] : tensor<4x3x3xf64>, tensor<4x3x3xf64>
// CHECK-NEXT: }

// A leaf that is not a broadcast would be a transposed copy: the transpose
// stays where the sum is used twice.
func.func @data_leaf(%y: tensor<4x3x3xf64>, %z: tensor<4x3x3xf64>) -> (tensor<4x3x3xf64>, tensor<4x3x3xf64>) {
  %two = stablehlo.constant dense<2.0> : tensor<4x3x3xf64>
  %s = stablehlo.multiply %y, %two : tensor<4x3x3xf64>
  %t = stablehlo.transpose %s, dims = [0, 2, 1] : (tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
  %u = stablehlo.multiply %s, %z : tensor<4x3x3xf64>
  return %t, %u : tensor<4x3x3xf64>, tensor<4x3x3xf64>
}

// CHECK-LABEL: func.func @data_leaf(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<4x3x3xf64>, %[[V1:[^ ,:)]+]]: tensor<4x3x3xf64>) -> (tensor<4x3x3xf64>, tensor<4x3x3xf64>) {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.multiply %[[V0]], %[[V2]] : tensor<4x3x3xf64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.transpose %[[V3]], dims = [0, 2, 1] : (tensor<4x3x3xf64>) -> tensor<4x3x3xf64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.multiply %[[V3]], %[[V1]] : tensor<4x3x3xf64>
// CHECK-NEXT: return %[[V4]], %[[V5]] : tensor<4x3x3xf64>, tensor<4x3x3xf64>
// CHECK-NEXT: }

// Every level of %x3 is read twice by the next and the result is transposed
// twice: each op is rebuilt once, not once per path or per transpose.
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
// CHECK-SAME: %[[A:[^ ,:)]+]]: tensor<4xf64>, %[[C:[^ ,:)]+]]: tensor<5xf64>)
// CHECK-DAG: %[[TWOT:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<5x4xf64>
// CHECK-DAG: %[[TWO:[^ ,:)]+]] = stablehlo.constant dense<2.000000e+00> : tensor<4x5xf64>
// CHECK-NEXT: %[[B:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[C]], dims = [1] : (tensor<5xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[BT:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0] : (tensor<5xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[X0:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[A]], dims = [0] : (tensor<4xf64>) -> tensor<4x5xf64>
// CHECK-NEXT: %[[X0T:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[A]], dims = [1] : (tensor<4xf64>) -> tensor<5x4xf64>
// CHECK-NEXT: %[[M1:[^ ,:)]+]] = stablehlo.multiply %[[X0]], %[[B]] : tensor<4x5xf64>
// CHECK-NEXT: %[[M1T:[^ ,:)]+]] = stablehlo.multiply %[[X0T]], %[[BT]] : tensor<5x4xf64>
// CHECK-NEXT: %[[X1:[^ ,:)]+]] = stablehlo.add %[[M1]], %[[X0]] : tensor<4x5xf64>
// CHECK-NEXT: %[[X1T:[^ ,:)]+]] = stablehlo.add %[[M1T]], %[[X0T]] : tensor<5x4xf64>
// CHECK-NEXT: %[[M2:[^ ,:)]+]] = stablehlo.multiply %[[X1]], %[[TWO]] : tensor<4x5xf64>
// CHECK-NEXT: %[[M2T:[^ ,:)]+]] = stablehlo.multiply %[[X1T]], %[[TWOT]] : tensor<5x4xf64>
// CHECK-NEXT: %[[X2:[^ ,:)]+]] = stablehlo.add %[[M2]], %[[X1]] : tensor<4x5xf64>
// CHECK-NEXT: %[[X2T:[^ ,:)]+]] = stablehlo.add %[[M2T]], %[[X1T]] : tensor<5x4xf64>
// CHECK-NEXT: %[[M3:[^ ,:)]+]] = stablehlo.multiply %[[X2]], %[[B]] : tensor<4x5xf64>
// CHECK-NEXT: %[[M3T:[^ ,:)]+]] = stablehlo.multiply %[[X2T]], %[[BT]] : tensor<5x4xf64>
// CHECK-NEXT: %[[X3:[^ ,:)]+]] = stablehlo.add %[[M3]], %[[X2]] : tensor<4x5xf64>
// CHECK-NEXT: %[[X3T:[^ ,:)]+]] = stablehlo.add %[[M3T]], %[[X2T]] : tensor<5x4xf64>
// CHECK-NEXT: %[[S:[^ ,:)]+]] = stablehlo.subtract %[[X3]], %[[X2]] : tensor<4x5xf64>
// CHECK-NEXT: return %[[S]], %[[X3T]], %[[X2T]] : tensor<4x5xf64>, tensor<5x4xf64>, tensor<5x4xf64>
// CHECK-NEXT: }
