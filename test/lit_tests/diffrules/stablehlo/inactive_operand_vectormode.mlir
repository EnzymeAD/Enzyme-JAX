// RUN: enzymexlamlir-opt %s --enzyme | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --arith-raise --enzyme-batch-to-stablehlo | stablehlo-translate - --interpret

// In vector forward mode, the zero shadow of an inactive operand holds one value
// per direction, like any other shadow, and each per-direction copy of the
// operation takes its own.

func.func private @pad(%x: tensor<2xf32>) -> tensor<5xf32> {
  %cst = stablehlo.constant dense<3.140000e+00> : tensor<f32>
  %0 = stablehlo.pad %x, %cst, low = [1], high = [1], interior = [1] : (tensor<2xf32>, tensor<f32>) -> tensor<5xf32>
  return %0 : tensor<5xf32>
}

func.func private @concat(%x: tensor<2xf32>, %c: tensor<3xf32>) -> tensor<5xf32> {
  %0 = stablehlo.concatenate %x, %c, dim = 0 : (tensor<2xf32>, tensor<3xf32>) -> tensor<5xf32>
  return %0 : tensor<5xf32>
}

func.func private @dus(%x: tensor<2xf32>, %c: tensor<5xf32>, %i: tensor<i32>) -> tensor<5xf32> {
  %0 = stablehlo.dynamic_update_slice %c, %x, %i : (tensor<5xf32>, tensor<2xf32>, tensor<i32>) -> tensor<5xf32>
  return %0 : tensor<5xf32>
}

func.func @main() {
  %x = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
  %dx = stablehlo.constant dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf32>
  %c3 = stablehlo.constant dense<[3.0, 4.0, 5.0]> : tensor<3xf32>
  %c5 = stablehlo.constant dense<[3.0, 4.0, 5.0, 6.0, 7.0]> : tensor<5xf32>
  %i = stablehlo.constant dense<2> : tensor<i32>

  %pad = enzyme.fwddiff @pad(%x, %dx) <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2 : i64}> : (tensor<2xf32>, tensor<2x2xf32>) -> tensor<2x5xf32>
  check.expect_almost_eq_const %pad, dense<[[0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]]> : tensor<2x5xf32>

  %concat = enzyme.fwddiff @concat(%x, %dx, %c3) <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2 : i64}> : (tensor<2xf32>, tensor<2x2xf32>, tensor<3xf32>) -> tensor<2x5xf32>
  check.expect_almost_eq_const %concat, dense<[[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]]> : tensor<2x5xf32>

  %dus = enzyme.fwddiff @dus(%x, %dx, %c5, %i) <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2 : i64}> : (tensor<2xf32>, tensor<2x2xf32>, tensor<5xf32>, tensor<i32>) -> tensor<2x5xf32>
  check.expect_almost_eq_const %dus, dense<[[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0]]> : tensor<2x5xf32>
  return
}

// CHECK:  func.func private @fwddiffe2pad(%[[x:.+]]: tensor<2xf32>, %[[dx:.+]]: tensor<2x2xf32>) -> tensor<2x5xf32> {
// CHECK-NEXT:    %[[pv:.+]] = stablehlo.constant dense<3.140000e+00> : tensor<f32>
// CHECK-NEXT:    %[[zero:.+]] = arith.constant dense<0.000000e+00> : tensor<2xf32>
// CHECK-NEXT:    %[[dx0:.+]] = enzyme.extract %[[dx]][0] : (tensor<2x2xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %[[z0:.+]] = enzyme.extract %[[zero]][0] : (tensor<2xf32>) -> tensor<f32>
// CHECK-NEXT:    %[[r0:.+]] = stablehlo.pad %[[dx0]], %[[z0]], low = [1], high = [1], interior = [1] : (tensor<2xf32>, tensor<f32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[dx1:.+]] = enzyme.extract %[[dx]][1] : (tensor<2x2xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %[[z1:.+]] = enzyme.extract %[[zero]][1] : (tensor<2xf32>) -> tensor<f32>
// CHECK-NEXT:    %[[r1:.+]] = stablehlo.pad %[[dx1]], %[[z1]], low = [1], high = [1], interior = [1] : (tensor<2xf32>, tensor<f32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[r:.+]] = enzyme.concat(%[[r0]], %[[r1]]) : (tensor<5xf32>, tensor<5xf32>) -> tensor<2x5xf32>
// CHECK-NEXT:    %{{.+}} = stablehlo.pad %[[x]], %[[pv]], low = [1], high = [1], interior = [1] : (tensor<2xf32>, tensor<f32>) -> tensor<5xf32>
// CHECK-NEXT:    return %[[r]] : tensor<2x5xf32>
// CHECK-NEXT:  }

// CHECK:  func.func private @fwddiffe2concat(%[[x:.+]]: tensor<2xf32>, %[[dx:.+]]: tensor<2x2xf32>, %[[c:.+]]: tensor<3xf32>) -> tensor<2x5xf32> {
// CHECK-NEXT:    %[[zero:.+]] = arith.constant dense<0.000000e+00> : tensor<2x3xf32>
// CHECK-NEXT:    %[[dx0:.+]] = enzyme.extract %[[dx]][0] : (tensor<2x2xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %[[z0:.+]] = enzyme.extract %[[zero]][0] : (tensor<2x3xf32>) -> tensor<3xf32>
// CHECK-NEXT:    %[[r0:.+]] = stablehlo.concatenate %[[dx0]], %[[z0]], dim = 0 : (tensor<2xf32>, tensor<3xf32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[dx1:.+]] = enzyme.extract %[[dx]][1] : (tensor<2x2xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %[[z1:.+]] = enzyme.extract %[[zero]][1] : (tensor<2x3xf32>) -> tensor<3xf32>
// CHECK-NEXT:    %[[r1:.+]] = stablehlo.concatenate %[[dx1]], %[[z1]], dim = 0 : (tensor<2xf32>, tensor<3xf32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[r:.+]] = enzyme.concat(%[[r0]], %[[r1]]) : (tensor<5xf32>, tensor<5xf32>) -> tensor<2x5xf32>
// CHECK-NEXT:    %{{.+}} = stablehlo.concatenate %[[x]], %[[c]], dim = 0 : (tensor<2xf32>, tensor<3xf32>) -> tensor<5xf32>
// CHECK-NEXT:    return %[[r]] : tensor<2x5xf32>
// CHECK-NEXT:  }

// CHECK:  func.func private @fwddiffe2dus(%[[x:.+]]: tensor<2xf32>, %[[dx:.+]]: tensor<2x2xf32>, %[[c:.+]]: tensor<5xf32>, %[[i:.+]]: tensor<i32>) -> tensor<2x5xf32> {
// CHECK-NEXT:    %[[zero:.+]] = arith.constant dense<0.000000e+00> : tensor<2x5xf32>
// CHECK-NEXT:    %[[z0:.+]] = enzyme.extract %[[zero]][0] : (tensor<2x5xf32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[dx0:.+]] = enzyme.extract %[[dx]][0] : (tensor<2x2xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %[[r0:.+]] = stablehlo.dynamic_update_slice %[[z0]], %[[dx0]], %[[i]] : (tensor<5xf32>, tensor<2xf32>, tensor<i32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[z1:.+]] = enzyme.extract %[[zero]][1] : (tensor<2x5xf32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[dx1:.+]] = enzyme.extract %[[dx]][1] : (tensor<2x2xf32>) -> tensor<2xf32>
// CHECK-NEXT:    %[[r1:.+]] = stablehlo.dynamic_update_slice %[[z1]], %[[dx1]], %[[i]] : (tensor<5xf32>, tensor<2xf32>, tensor<i32>) -> tensor<5xf32>
// CHECK-NEXT:    %[[r:.+]] = enzyme.concat(%[[r0]], %[[r1]]) : (tensor<5xf32>, tensor<5xf32>) -> tensor<2x5xf32>
// CHECK-NEXT:    %{{.+}} = stablehlo.dynamic_update_slice %[[c]], %[[x]], %[[i]] : (tensor<5xf32>, tensor<2xf32>, tensor<i32>) -> tensor<5xf32>
// CHECK-NEXT:    return %[[r]] : tensor<2x5xf32>
// CHECK-NEXT:  }
