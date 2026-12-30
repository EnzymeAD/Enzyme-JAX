// RUN: enzymexlamlir-opt %s --enzyme | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --arith-raise --enzyme-batch-to-stablehlo | stablehlo-translate - --interpret

// In vector forward mode a shadow has a leading dimension holding one tangent
// per direction. A scalar predicate has to select whole tangents, and a
// predicate of the shape of the values has to apply to each direction.

func.func private @scalar(%c: tensor<i1>, %x: tensor<3xf32>, %y: tensor<3xf32>) -> tensor<3xf32> {
  %0 = stablehlo.select %c, %x, %y : tensor<i1>, tensor<3xf32>
  return %0 : tensor<3xf32>
}

func.func private @elementwise(%c: tensor<3xi1>, %x: tensor<3xf32>, %y: tensor<3xf32>) -> tensor<3xf32> {
  %0 = stablehlo.select %c, %x, %y : tensor<3xi1>, tensor<3xf32>
  return %0 : tensor<3xf32>
}

func.func @main() {
  %x = stablehlo.constant dense<1.0> : tensor<3xf32>
  %y = stablehlo.constant dense<2.0> : tensor<3xf32>
  %dx = stablehlo.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %dy = stablehlo.constant dense<[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]> : tensor<2x3xf32>
  %true = stablehlo.constant dense<true> : tensor<i1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %mask = stablehlo.constant dense<[true, false, true]> : tensor<3xi1>

  %t = enzyme.fwddiff @scalar(%true, %x, %dx, %y, %dy) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2 : i64}> : (tensor<i1>, tensor<3xf32>, tensor<2x3xf32>, tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  check.expect_almost_eq_const %t, dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>

  %f = enzyme.fwddiff @scalar(%false, %x, %dx, %y, %dy) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2 : i64}> : (tensor<i1>, tensor<3xf32>, tensor<2x3xf32>, tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  check.expect_almost_eq_const %f, dense<[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]> : tensor<2x3xf32>

  %e = enzyme.fwddiff @elementwise(%mask, %x, %dx, %y, %dy) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2 : i64}> : (tensor<3xi1>, tensor<3xf32>, tensor<2x3xf32>, tensor<3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  check.expect_almost_eq_const %e, dense<[[1.0, 20.0, 3.0], [4.0, 50.0, 6.0]]> : tensor<2x3xf32>
  return
}

// CHECK:  func.func private @fwddiffe2scalar(%[[c:.+]]: tensor<i1>, %[[x:.+]]: tensor<3xf32>, %[[dx:.+]]: tensor<2x3xf32>, %[[y:.+]]: tensor<3xf32>, %[[dy:.+]]: tensor<2x3xf32>) -> tensor<2x3xf32> {
// CHECK-NEXT:    %[[c3:.+]] = stablehlo.broadcast_in_dim %[[c]], dims = [] : (tensor<i1>) -> tensor<3xi1>
// CHECK-NEXT:    %[[bc:.+]] = "enzyme.broadcast"(%[[c3]]) <{shape = array<i64: 2>}> : (tensor<3xi1>) -> tensor<2x3xi1>
// CHECK-NEXT:    %[[r:.+]] = stablehlo.select %[[bc]], %[[dx]], %[[dy]] : tensor<2x3xi1>, tensor<2x3xf32>
// CHECK-NEXT:    %{{.+}} = stablehlo.select %[[c]], %[[x]], %[[y]] : tensor<i1>, tensor<3xf32>
// CHECK-NEXT:    return %[[r]] : tensor<2x3xf32>
// CHECK-NEXT:  }

// CHECK:  func.func private @fwddiffe2elementwise(%[[c:.+]]: tensor<3xi1>, %[[x:.+]]: tensor<3xf32>, %[[dx:.+]]: tensor<2x3xf32>, %[[y:.+]]: tensor<3xf32>, %[[dy:.+]]: tensor<2x3xf32>) -> tensor<2x3xf32> {
// CHECK-NEXT:    %[[bc:.+]] = "enzyme.broadcast"(%[[c]]) <{shape = array<i64: 2>}> : (tensor<3xi1>) -> tensor<2x3xi1>
// CHECK-NEXT:    %[[r:.+]] = stablehlo.select %[[bc]], %[[dx]], %[[dy]] : tensor<2x3xi1>, tensor<2x3xf32>
// CHECK-NEXT:    %{{.+}} = stablehlo.select %[[c]], %[[x]], %[[y]] : tensor<3xi1>, tensor<3xf32>
// CHECK-NEXT:    return %[[r]] : tensor<2x3xf32>
// CHECK-NEXT:  }
