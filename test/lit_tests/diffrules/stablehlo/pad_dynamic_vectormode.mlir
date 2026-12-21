// RUN: enzymexlamlir-opt %s --enzyme | FileCheck %s

// Dynamic pad with an inactive padding value still batches into a single pad;
// with an active padding value it falls back to per-lane cloning instead of
// constructing static-only mask constants or broadcasts.
func.func private @pad_dyn(%x: tensor<?xf64>, %pv: tensor<f64>) -> tensor<?xf64> {
  %r = stablehlo.pad %x, %pv, low = [1], high = [1], interior = [0] : (tensor<?xf64>, tensor<f64>) -> tensor<?xf64>
  return %r : tensor<?xf64>
}

func.func @main(%x: tensor<?xf64>, %dx: tensor<2x?xf64>, %pv: tensor<f64>, %dpv: tensor<2xf64>) -> (tensor<2x?xf64>, tensor<2x?xf64>) {
  %c = enzyme.fwddiff @pad_dyn(%x, %dx, %pv) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<?xf64>, tensor<2x?xf64>, tensor<f64>) -> tensor<2x?xf64>
  %a = enzyme.fwddiff @pad_dyn(%x, %dx, %pv, %dpv) <{
    activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<?xf64>, tensor<2x?xf64>, tensor<f64>, tensor<2xf64>) -> tensor<2x?xf64>
  return %c, %a : tensor<2x?xf64>, tensor<2x?xf64>
}

// CHECK-LABEL: func.func private @fwddiffe2pad_dyn(%arg0: tensor<?xf64>, %arg1: tensor<2x?xf64>, %arg2: tensor<f64>) -> tensor<2x?xf64>
// CHECK-NEXT:    arith.constant dense<0.000000e+00> : tensor<2xf64>
// CHECK-NEXT:    %[[Z:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[R:.+]] = stablehlo.pad %arg1, %[[Z]], low = [0, 1], high = [0, 1], interior = [0, 0] : (tensor<2x?xf64>, tensor<f64>) -> tensor<2x?xf64>
// CHECK:         return %[[R]] : tensor<2x?xf64>

// CHECK-LABEL: func.func private @fwddiffe2pad_dyn_0(%arg0: tensor<?xf64>, %arg1: tensor<2x?xf64>, %arg2: tensor<f64>, %arg3: tensor<2xf64>) -> tensor<2x?xf64>
// CHECK-NEXT:    %[[X0:.+]] = enzyme.extract %arg1[0] : (tensor<2x?xf64>) -> tensor<?xf64>
// CHECK-NEXT:    %[[P0:.+]] = enzyme.extract %arg3[0] : (tensor<2xf64>) -> tensor<f64>
// CHECK-NEXT:    %[[R0:.+]] = stablehlo.pad %[[X0]], %[[P0]], low = [1], high = [1], interior = [0] : (tensor<?xf64>, tensor<f64>) -> tensor<?xf64>
// CHECK-NEXT:    %[[X1:.+]] = enzyme.extract %arg1[1] : (tensor<2x?xf64>) -> tensor<?xf64>
// CHECK-NEXT:    %[[P1:.+]] = enzyme.extract %arg3[1] : (tensor<2xf64>) -> tensor<f64>
// CHECK-NEXT:    %[[R1:.+]] = stablehlo.pad %[[X1]], %[[P1]], low = [1], high = [1], interior = [0] : (tensor<?xf64>, tensor<f64>) -> tensor<?xf64>
// CHECK-NEXT:    %[[R:.+]] = enzyme.concat(%[[R0]], %[[R1]]) : (tensor<?xf64>, tensor<?xf64>) -> tensor<2x?xf64>
// CHECK:         return %[[R]] : tensor<2x?xf64>
