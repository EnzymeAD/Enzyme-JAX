// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-batch | stablehlo-translate - --interpret
// RUN: enzymexlamlir-opt %s --enzyme-batch --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect

func.func private @pad_nd(%x: tensor<2xf64>, %pv: tensor<f64>) -> tensor<3xf64> {
  %r = stablehlo.pad %x, %pv, low = [-1], high = [1], interior = [1] : (tensor<2xf64>, tensor<f64>) -> tensor<3xf64>
  return %r : tensor<3xf64>
}

func.func private @pad_neg(%x: tensor<2x2xf64>, %pv: tensor<f64>) -> tensor<2x2xf64> {
  %r = stablehlo.pad %x, %pv, low = [-1, 1], high = [1, -1], interior = [0, 0] : (tensor<2x2xf64>, tensor<f64>) -> tensor<2x2xf64>
  return %r : tensor<2x2xf64>
}

func.func private @pad_complex(%x: tensor<1xcomplex<f64>>, %pv: tensor<complex<f64>>) -> tensor<2xcomplex<f64>> {
  %r = stablehlo.pad %x, %pv, low = [1], high = [0], interior = [0] : (tensor<1xcomplex<f64>>, tensor<complex<f64>>) -> tensor<2xcomplex<f64>>
  return %r : tensor<2xcomplex<f64>>
}

func.func @main() {
  %x = stablehlo.constant dense<[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]> : tensor<2x2x2xf64>
  %pv = stablehlo.constant dense<[[10.0, 20.0], [30.0, 40.0]]> : tensor<2x2xf64>
  %r = enzyme.batch @pad_nd(%x, %pv) <{batch_shape = array<i64: 2, 2>}> : (tensor<2x2x2xf64>, tensor<2x2xf64>) -> tensor<2x2x3xf64>
  check.expect_almost_eq_const %r, dense<[[[10.0, 2.0, 10.0], [20.0, 4.0, 20.0]], [[30.0, 6.0, 30.0], [40.0, 8.0, 40.0]]]> : tensor<2x2x3xf64>

  %pv1 = stablehlo.constant dense<[10.0, 20.0]> : tensor<2xf64>
  %rn = enzyme.batch @pad_neg(%x, %pv1) <{batch_shape = array<i64: 2>}> : (tensor<2x2x2xf64>, tensor<2xf64>) -> tensor<2x2x2xf64>
  check.expect_almost_eq_const %rn, dense<[[[10.0, 3.0], [10.0, 10.0]], [[20.0, 7.0], [20.0, 20.0]]]> : tensor<2x2x2xf64>

  %xc = stablehlo.constant dense<[[(1.0, 2.0)], [(3.0, 4.0)]]> : tensor<2x1xcomplex<f64>>
  %pvc = stablehlo.constant dense<[(5.0, 6.0), (7.0, 8.0)]> : tensor<2xcomplex<f64>>
  %rc = enzyme.batch @pad_complex(%xc, %pvc) <{batch_shape = array<i64: 2>}> : (tensor<2x1xcomplex<f64>>, tensor<2xcomplex<f64>>) -> tensor<2x2xcomplex<f64>>
  %expc = stablehlo.constant dense<[[(5.0, 6.0), (1.0, 2.0)], [(7.0, 8.0), (3.0, 4.0)]]> : tensor<2x2xcomplex<f64>>
  "check.expect_eq"(%rc, %expc) : (tensor<2x2xcomplex<f64>>, tensor<2x2xcomplex<f64>>) -> ()
  return
}

// CHECK-LABEL: func.func private @batched_pad_nd(%arg0: tensor<2x2x2xf64>, %arg1: tensor<2x2xf64>) -> tensor<2x2x3xf64>
// CHECK-NEXT:    %[[Z:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[P:.+]] = stablehlo.pad %arg0, %[[Z]], low = [0, 0, -1], high = [0, 0, 1], interior = [0, 0, 1] : (tensor<2x2x2xf64>, tensor<f64>) -> tensor<2x2x3xf64>
// CHECK-NEXT:    %[[BC:.+]] = stablehlo.broadcast_in_dim %arg1, dims = [0, 1] : (tensor<2x2xf64>) -> tensor<2x2x3xf64>
// CHECK-NEXT:    %[[T:.+]] = stablehlo.constant dense<true> : tensor<2x2x2xi1>
// CHECK-NEXT:    %[[F:.+]] = stablehlo.constant dense<false> : tensor<i1>
// CHECK-NEXT:    %[[M:.+]] = stablehlo.pad %[[T]], %[[F]], low = [0, 0, -1], high = [0, 0, 1], interior = [0, 0, 1] : (tensor<2x2x2xi1>, tensor<i1>) -> tensor<2x2x3xi1>
// CHECK-NEXT:    %[[S:.+]] = stablehlo.select %[[M]], %[[P]], %[[BC]] : tensor<2x2x3xi1>, tensor<2x2x3xf64>
// CHECK-NEXT:    return %[[S]] : tensor<2x2x3xf64>

// CHECK-LABEL: func.func private @batched_pad_complex(%arg0: tensor<2x1xcomplex<f64>>, %arg1: tensor<2xcomplex<f64>>) -> tensor<2x2xcomplex<f64>>
// CHECK-NEXT:    %{{.+}} = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f64>>
