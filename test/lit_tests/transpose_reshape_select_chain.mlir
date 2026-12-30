// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=transpose_select;transpose_elementwise(1);reshape_select;reshape_elementwise(1) max-iterations=2" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// The transpose and the reshape move up the whole chain in one iteration over
// the function; the second iteration only finds that nothing is left to do.

// CHECK-LABEL: func.func @transpose(
// CHECK-COUNT-3: stablehlo.select %{{.*}} : tensor<i1>, tensor<3x4xf64>
// CHECK-NOT: stablehlo.select
// CHECK: return
func.func @transpose(%x: tensor<4x3xf64>, %p: tensor<i1>) -> tensor<3x4xf64> {
  %n0 = stablehlo.negate %x : tensor<4x3xf64>
  %s0 = stablehlo.select %p, %n0, %x : tensor<i1>, tensor<4x3xf64>
  %n1 = stablehlo.negate %s0 : tensor<4x3xf64>
  %s1 = stablehlo.select %p, %n1, %x : tensor<i1>, tensor<4x3xf64>
  %n2 = stablehlo.negate %s1 : tensor<4x3xf64>
  %s2 = stablehlo.select %p, %n2, %x : tensor<i1>, tensor<4x3xf64>
  %t = stablehlo.transpose %s2, dims = [1, 0] : (tensor<4x3xf64>) -> tensor<3x4xf64>
  return %t : tensor<3x4xf64>
}

// CHECK-LABEL: func.func @reshape(
// CHECK-COUNT-3: stablehlo.select %{{.*}} : tensor<i1>, tensor<12xf64>
// CHECK-NOT: stablehlo.select
// CHECK: return
func.func @reshape(%x: tensor<4x3xf64>, %p: tensor<i1>) -> tensor<12xf64> {
  %n0 = stablehlo.negate %x : tensor<4x3xf64>
  %s0 = stablehlo.select %p, %n0, %x : tensor<i1>, tensor<4x3xf64>
  %n1 = stablehlo.negate %s0 : tensor<4x3xf64>
  %s1 = stablehlo.select %p, %n1, %x : tensor<i1>, tensor<4x3xf64>
  %n2 = stablehlo.negate %s1 : tensor<4x3xf64>
  %s2 = stablehlo.select %p, %n2, %x : tensor<i1>, tensor<4x3xf64>
  %r = stablehlo.reshape %s2 : (tensor<4x3xf64>) -> tensor<12xf64>
  return %r : tensor<12xf64>
}
