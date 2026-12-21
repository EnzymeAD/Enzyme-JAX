// RUN: enzymexlamlir-opt %s --enzyme | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --arith-raise --enzyme-batch-to-stablehlo | stablehlo-translate - --interpret

func.func private @pad_active_pv(%x: tensor<2xf64>, %pv: tensor<f64>) -> tensor<4xf64> {
  %r = stablehlo.pad %x, %pv, low = [1], high = [0], interior = [1] : (tensor<2xf64>, tensor<f64>) -> tensor<4xf64>
  return %r : tensor<4xf64>
}

func.func private @dus_0d(%a: tensor<f64>, %b: tensor<f64>) -> tensor<f64> {
  %r = stablehlo.dynamic_update_slice %a, %b : (tensor<f64>, tensor<f64>) -> tensor<f64>
  return %r : tensor<f64>
}

func.func private @dus_ui32(%base: tensor<3x3xf64>, %upd: tensor<1x1xf64>, %idx: tensor<ui32>) -> tensor<3x3xf64> {
  %r = stablehlo.dynamic_update_slice %base, %upd, %idx, %idx : (tensor<3x3xf64>, tensor<1x1xf64>, tensor<ui32>, tensor<ui32>) -> tensor<3x3xf64>
  return %r : tensor<3x3xf64>
}

func.func private @slice_ds_bcast(%x: tensor<4xf64>, %i: tensor<i32>) -> tensor<2x2xf64> {
  %s = stablehlo.slice %x [0:2] : (tensor<4xf64>) -> tensor<2xf64>
  %d = stablehlo.dynamic_slice %x, %i, sizes = [2] : (tensor<4xf64>, tensor<i32>) -> tensor<2xf64>
  %a = stablehlo.add %s, %d : tensor<2xf64>
  %b = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<2xf64>) -> tensor<2x2xf64>
  return %b : tensor<2x2xf64>
}

func.func private @concat_mixed(%theta: tensor<2xf64>, %p: tensor<1xf64>) -> tensor<2xf64> {
  %s0 = stablehlo.slice %theta [0:1] : (tensor<2xf64>) -> tensor<1xf64>
  %s1 = stablehlo.slice %theta [1:2] : (tensor<2xf64>) -> tensor<1xf64>
  %c1 = stablehlo.concatenate %s0, %s1, dim = 0 : (tensor<1xf64>, tensor<1xf64>) -> tensor<2xf64>
  %c2 = stablehlo.concatenate %p, %s1, dim = 0 : (tensor<1xf64>, tensor<1xf64>) -> tensor<2xf64>
  %r = stablehlo.add %c1, %c2 : tensor<2xf64>
  return %r : tensor<2xf64>
}

func.func @main() {
  %x = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf64>
  %dx = stablehlo.constant dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf64>
  %pv = stablehlo.constant dense<9.0> : tensor<f64>
  %dpv = stablehlo.constant dense<[3.0, 7.0]> : tensor<2xf64>
  %pr = enzyme.fwddiff @pad_active_pv(%x, %dx, %pv, %dpv) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<2xf64>, tensor<2x2xf64>, tensor<f64>, tensor<2xf64>) -> tensor<2x4xf64>
  check.expect_almost_eq_const %pr, dense<[[3.0, 1.0, 3.0, 0.0], [7.0, 0.0, 7.0, 1.0]]> : tensor<2x4xf64>

  %d0 = enzyme.fwddiff @dus_0d(%pv, %pv, %dpv) <{
    activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<f64>, tensor<f64>, tensor<2xf64>) -> tensor<2xf64>
  check.expect_almost_eq_const %d0, dense<[3.0, 7.0]> : tensor<2xf64>

  %base = stablehlo.constant dense<0.0> : tensor<3x3xf64>
  %upd = stablehlo.constant dense<[[4.0]]> : tensor<1x1xf64>
  %dupd = stablehlo.constant dense<[[[2.0]], [[5.0]]]> : tensor<2x1x1xf64>
  %ui = stablehlo.constant dense<1> : tensor<ui32>
  %du = enzyme.fwddiff @dus_ui32(%base, %upd, %dupd, %ui) <{
    activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<3x3xf64>, tensor<1x1xf64>, tensor<2x1x1xf64>, tensor<ui32>) -> tensor<2x3x3xf64>
  check.expect_almost_eq_const %du, dense<[
    [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 0.0]]
  ]> : tensor<2x3x3xf64>

  %x4 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf64>
  %dx4 = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]> : tensor<2x4xf64>
  %i2 = stablehlo.constant dense<2> : tensor<i32>
  %sb = enzyme.fwddiff @slice_ds_bcast(%x4, %dx4, %i2) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<4xf64>, tensor<2x4xf64>, tensor<i32>) -> tensor<2x2x2xf64>
  check.expect_almost_eq_const %sb, dense<[
    [[4.0, 4.0], [6.0, 6.0]],
    [[40.0, 40.0], [60.0, 60.0]]
  ]> : tensor<2x2x2xf64>

  %p = stablehlo.constant dense<[5.0]> : tensor<1xf64>
  %cm = enzyme.fwddiff @concat_mixed(%x, %dx, %p) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<2xf64>, tensor<2x2xf64>, tensor<1xf64>) -> tensor<2x2xf64>
  check.expect_almost_eq_const %cm, dense<[[1.0, 0.0], [0.0, 2.0]]> : tensor<2x2xf64>
  return
}

// CHECK-LABEL: func.func private @fwddiffe2pad_active_pv(%arg0: tensor<2xf64>, %arg1: tensor<2x2xf64>, %arg2: tensor<f64>, %arg3: tensor<2xf64>) -> tensor<2x4xf64>
// CHECK-NEXT:    %[[Z:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[P:.+]] = stablehlo.pad %arg1, %[[Z]], low = [0, 1], high = [0, 0], interior = [0, 1] : (tensor<2x2xf64>, tensor<f64>) -> tensor<2x4xf64>
// CHECK-NEXT:    %[[BC:.+]] = stablehlo.broadcast_in_dim %arg3, dims = [0] : (tensor<2xf64>) -> tensor<2x4xf64>
// CHECK-NEXT:    %[[T:.+]] = stablehlo.constant dense<true> : tensor<2x2xi1>
// CHECK-NEXT:    %[[F:.+]] = stablehlo.constant dense<false> : tensor<i1>
// CHECK-NEXT:    %[[M:.+]] = stablehlo.pad %[[T]], %[[F]], low = [0, 1], high = [0, 0], interior = [0, 1] : (tensor<2x2xi1>, tensor<i1>) -> tensor<2x4xi1>
// CHECK-NEXT:    %[[S:.+]] = stablehlo.select %[[M]], %[[P]], %[[BC]] : tensor<2x4xi1>, tensor<2x4xf64>
// CHECK:         return %[[S]] : tensor<2x4xf64>

// CHECK-LABEL: func.func private @fwddiffe2dus_0d(%arg0: tensor<f64>, %arg1: tensor<f64>, %arg2: tensor<2xf64>) -> tensor<2xf64>
// CHECK-NEXT:    %[[Z:.+]] = arith.constant dense<0.000000e+00> : tensor<2xf64>
// CHECK-NEXT:    %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT:    %[[R:.+]] = stablehlo.dynamic_update_slice %[[Z]], %arg2, %[[C0]] : (tensor<2xf64>, tensor<2xf64>, tensor<i64>) -> tensor<2xf64>
// CHECK:         return %[[R]] : tensor<2xf64>

// CHECK-LABEL: func.func private @fwddiffe2dus_ui32(%arg0: tensor<3x3xf64>, %arg1: tensor<1x1xf64>, %arg2: tensor<2x1x1xf64>, %arg3: tensor<ui32>) -> tensor<2x3x3xf64>
// CHECK-NEXT:    %[[Z:.+]] = arith.constant dense<0.000000e+00> : tensor<2x3x3xf64>
// CHECK-NEXT:    %[[C0:.+]] = stablehlo.constant dense<0> : tensor<ui32>
// CHECK-NEXT:    %[[R:.+]] = stablehlo.dynamic_update_slice %[[Z]], %arg2, %[[C0]], %arg3, %arg3 : (tensor<2x3x3xf64>, tensor<2x1x1xf64>, tensor<ui32>, tensor<ui32>, tensor<ui32>) -> tensor<2x3x3xf64>
// CHECK:         return %[[R]] : tensor<2x3x3xf64>

// CHECK-LABEL: func.func private @fwddiffe2slice_ds_bcast(%arg0: tensor<4xf64>, %arg1: tensor<2x4xf64>, %arg2: tensor<i32>) -> tensor<2x2x2xf64>
// CHECK-NEXT:    %[[S:.+]] = stablehlo.slice %arg1 [0:2, 0:2] : (tensor<2x4xf64>) -> tensor<2x2xf64>
// CHECK-NEXT:    stablehlo.slice %arg0 [0:2]
// CHECK-NEXT:    %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NEXT:    %[[D:.+]] = stablehlo.dynamic_slice %arg1, %[[C0]], %arg2, sizes = [2, 2] : (tensor<2x4xf64>, tensor<i32>, tensor<i32>) -> tensor<2x2xf64>
// CHECK-NEXT:    stablehlo.dynamic_slice %arg0, %arg2, sizes = [2]
// CHECK-NEXT:    %[[A:.+]] = stablehlo.add %[[S]], %[[D]] : tensor<2x2xf64>
// CHECK-NEXT:    stablehlo.add
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[A]], dims = [0, 1] : (tensor<2x2xf64>) -> tensor<2x2x2xf64>
// CHECK:         return %[[B]] : tensor<2x2x2xf64>

// CHECK-LABEL: func.func private @fwddiffe2concat_mixed(%arg0: tensor<2xf64>, %arg1: tensor<2x2xf64>, %arg2: tensor<1xf64>) -> tensor<2x2xf64>
// CHECK-NEXT:    %[[S0:.+]] = stablehlo.slice %arg1 [0:2, 0:1] : (tensor<2x2xf64>) -> tensor<2x1xf64>
// CHECK-NEXT:    stablehlo.slice %arg0 [0:1]
// CHECK-NEXT:    %[[S1:.+]] = stablehlo.slice %arg1 [0:2, 1:2] : (tensor<2x2xf64>) -> tensor<2x1xf64>
// CHECK-NEXT:    stablehlo.slice %arg0 [1:2]
// CHECK-NEXT:    %[[C1:.+]] = stablehlo.concatenate %[[S0]], %[[S1]], dim = 1 : (tensor<2x1xf64>, tensor<2x1xf64>) -> tensor<2x2xf64>
// CHECK-NEXT:    stablehlo.concatenate
// CHECK-NEXT:    %[[Z:.+]] = arith.constant dense<0.000000e+00> : tensor<2x1xf64>
// CHECK-NEXT:    %[[C2:.+]] = stablehlo.concatenate %[[Z]], %[[S1]], dim = 1 : (tensor<2x1xf64>, tensor<2x1xf64>) -> tensor<2x2xf64>
// CHECK-NEXT:    stablehlo.concatenate
// CHECK-NEXT:    %[[R:.+]] = stablehlo.add %[[C1]], %[[C2]] : tensor<2x2xf64>
// CHECK:         return %[[R]] : tensor<2x2xf64>
