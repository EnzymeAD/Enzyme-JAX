// RUN: enzymexlamlir-opt --lower-enzymexla-linalg %s | FileCheck %s

// CHECK-LABEL: func.func @square(
// CHECK-DAG:     %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4x4xf32>
// CHECK-DAG:     %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<i32>)
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[OUT]], %[[TAU]] : (tensor<4x4xf32>, tensor<4xf32>) -> tensor<4x4xf32>
// CHECK-DAG:     %[[ROWS:.+]] = stablehlo.iota dim = 0 : tensor<4x4xi64>
// CHECK-DAG:     %[[COLS:.+]] = stablehlo.iota dim = 1 : tensor<4x4xi64>
// CHECK:         %[[UPPER:.+]] = stablehlo.compare LE, %[[ROWS]], %[[COLS]] : (tensor<4x4xi64>, tensor<4x4xi64>) -> tensor<4x4xi1>
// CHECK:         %[[R:.+]] = stablehlo.select %[[UPPER]], %[[OUT]], %[[ZERO]] : tensor<4x4xi1>, tensor<4x4xf32>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>
func.func @square(%arg0: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @tall(
// CHECK:         %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<7x4xf64>) -> (tensor<7x4xf64>, tensor<4xf64>, tensor<i32>)
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[OUT]], %[[TAU]] : (tensor<7x4xf64>, tensor<4xf64>) -> tensor<7x4xf64>
// CHECK:         %[[TOP:.+]] = stablehlo.slice %[[OUT]] [0:4, 0:4] : (tensor<7x4xf64>) -> tensor<4x4xf64>
// CHECK:         %[[R:.+]] = stablehlo.select %{{.+}}, %[[TOP]], %{{.+}} : tensor<4x4xi1>, tensor<4x4xf64>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<7x4xf64>, tensor<4x4xf64>, tensor<i32>
func.func @tall(%arg0: tensor<7x4xf64>) -> (tensor<7x4xf64>, tensor<4x4xf64>, tensor<i32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<7x4xf64>) -> (tensor<7x4xf64>, tensor<4x4xf64>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<7x4xf64>, tensor<4x4xf64>, tensor<i32>
}

// CHECK-LABEL: func.func @wide(
// CHECK:         %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<3x5xcomplex<f32>>) -> (tensor<3x5xcomplex<f32>>, tensor<3xcomplex<f32>>, tensor<i32>)
// CHECK:         %[[LEFT:.+]] = stablehlo.slice %[[OUT]] [0:3, 0:3] : (tensor<3x5xcomplex<f32>>) -> tensor<3x3xcomplex<f32>>
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[LEFT]], %[[TAU]] : (tensor<3x3xcomplex<f32>>, tensor<3xcomplex<f32>>) -> tensor<3x3xcomplex<f32>>
// CHECK:         %[[R:.+]] = stablehlo.select %{{.+}}, %[[OUT]], %{{.+}} : tensor<3x5xi1>, tensor<3x5xcomplex<f32>>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<3x3xcomplex<f32>>, tensor<3x5xcomplex<f32>>, tensor<i32>
func.func @wide(%arg0: tensor<3x5xcomplex<f32>>) -> (tensor<3x3xcomplex<f32>>, tensor<3x5xcomplex<f32>>, tensor<i32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<3x5xcomplex<f32>>) -> (tensor<3x3xcomplex<f32>>, tensor<3x5xcomplex<f32>>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<3x3xcomplex<f32>>, tensor<3x5xcomplex<f32>>, tensor<i32>
}

// CHECK-LABEL: func.func @batched_tall(
// CHECK-DAG:     %[[ZERO:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2x4x4xcomplex<f64>>
// CHECK-DAG:     %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<2x7x4xcomplex<f64>>) -> (tensor<2x7x4xcomplex<f64>>, tensor<2x4xcomplex<f64>>, tensor<2xi32>)
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[OUT]], %[[TAU]] : (tensor<2x7x4xcomplex<f64>>, tensor<2x4xcomplex<f64>>) -> tensor<2x7x4xcomplex<f64>>
// CHECK:         %[[TOP:.+]] = stablehlo.slice %[[OUT]] [0:2, 0:4, 0:4] : (tensor<2x7x4xcomplex<f64>>) -> tensor<2x4x4xcomplex<f64>>
// CHECK-DAG:     %[[ROWS:.+]] = stablehlo.iota dim = 1 : tensor<2x4x4xi64>
// CHECK-DAG:     %[[COLS:.+]] = stablehlo.iota dim = 2 : tensor<2x4x4xi64>
// CHECK:         %[[UPPER:.+]] = stablehlo.compare LE, %[[ROWS]], %[[COLS]] : (tensor<2x4x4xi64>, tensor<2x4x4xi64>) -> tensor<2x4x4xi1>
// CHECK:         %[[R:.+]] = stablehlo.select %[[UPPER]], %[[TOP]], %[[ZERO]] : tensor<2x4x4xi1>, tensor<2x4x4xcomplex<f64>>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<2x7x4xcomplex<f64>>, tensor<2x4x4xcomplex<f64>>, tensor<2xi32>
func.func @batched_tall(%arg0: tensor<2x7x4xcomplex<f64>>) -> (tensor<2x7x4xcomplex<f64>>, tensor<2x4x4xcomplex<f64>>, tensor<2xi32>) {
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<2x7x4xcomplex<f64>>) -> (tensor<2x7x4xcomplex<f64>>, tensor<2x4x4xcomplex<f64>>, tensor<2xi32>)
  return %0#0, %0#1, %0#2 : tensor<2x7x4xcomplex<f64>>, tensor<2x4x4xcomplex<f64>>, tensor<2xi32>
}

// CHECK-LABEL: func.func @tall_full(
// CHECK-DAG:     %[[PADVAL:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-DAG:     %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<7x4xf64>) -> (tensor<7x4xf64>, tensor<4xf64>, tensor<i64>)
// CHECK:         %[[PADDED:.+]] = stablehlo.pad %[[OUT]], %[[PADVAL]], low = [0, 0], high = [0, 3], interior = [0, 0] : (tensor<7x4xf64>, tensor<f64>) -> tensor<7x7xf64>
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[PADDED]], %[[TAU]] : (tensor<7x7xf64>, tensor<4xf64>) -> tensor<7x7xf64>
// CHECK:         %[[R:.+]] = stablehlo.select %{{.+}}, %[[OUT]], %{{.+}} : tensor<7x4xi1>, tensor<7x4xf64>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<7x7xf64>, tensor<7x4xf64>, tensor<i64>
func.func @tall_full(%arg0: tensor<7x4xf64>) -> (tensor<7x7xf64>, tensor<7x4xf64>, tensor<i64>) {
  %0:3 = enzymexla.linalg.qr %arg0 <{full = true}> : (tensor<7x4xf64>) -> (tensor<7x7xf64>, tensor<7x4xf64>, tensor<i64>)
  return %0#0, %0#1, %0#2 : tensor<7x7xf64>, tensor<7x4xf64>, tensor<i64>
}

// CHECK-LABEL: func.func @wide_full(
// CHECK:         %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<3x5xf32>) -> (tensor<3x5xf32>, tensor<3xf32>, tensor<i64>)
// CHECK:         %[[LEFT:.+]] = stablehlo.slice %[[OUT]] [0:3, 0:3] : (tensor<3x5xf32>) -> tensor<3x3xf32>
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[LEFT]], %[[TAU]] : (tensor<3x3xf32>, tensor<3xf32>) -> tensor<3x3xf32>
// CHECK:         %[[R:.+]] = stablehlo.select %{{.+}}, %[[OUT]], %{{.+}} : tensor<3x5xi1>, tensor<3x5xf32>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<3x3xf32>, tensor<3x5xf32>, tensor<i64>
func.func @wide_full(%arg0: tensor<3x5xf32>) -> (tensor<3x3xf32>, tensor<3x5xf32>, tensor<i64>) {
  %0:3 = enzymexla.linalg.qr %arg0 <{full = true}> : (tensor<3x5xf32>) -> (tensor<3x3xf32>, tensor<3x5xf32>, tensor<i64>)
  return %0#0, %0#1, %0#2 : tensor<3x3xf32>, tensor<3x5xf32>, tensor<i64>
}

// CHECK-LABEL: func.func @batched_tall_full(
// CHECK-DAG:     %[[ZERO:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<2x3x7x4xcomplex<f64>>
// CHECK-DAG:     %[[PADVAL:.+]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f64>>
// CHECK-DAG:     %[[OUT:.+]], %[[TAU:.+]], %[[INFO:.+]] = enzymexla.lapack.geqrf %arg0 : (tensor<2x3x7x4xcomplex<f64>>) -> (tensor<2x3x7x4xcomplex<f64>>, tensor<2x3x4xcomplex<f64>>, tensor<2x3xi64>)
// CHECK:         %[[PADDED:.+]] = stablehlo.pad %[[OUT]], %[[PADVAL]], low = [0, 0, 0, 0], high = [0, 0, 0, 3], interior = [0, 0, 0, 0] : (tensor<2x3x7x4xcomplex<f64>>, tensor<complex<f64>>) -> tensor<2x3x7x7xcomplex<f64>>
// CHECK:         %[[Q:.+]] = enzymexla.lapack.orgqr %[[PADDED]], %[[TAU]] : (tensor<2x3x7x7xcomplex<f64>>, tensor<2x3x4xcomplex<f64>>) -> tensor<2x3x7x7xcomplex<f64>>
// CHECK-DAG:     %[[ROWS:.+]] = stablehlo.iota dim = 2 : tensor<2x3x7x4xi64>
// CHECK-DAG:     %[[COLS:.+]] = stablehlo.iota dim = 3 : tensor<2x3x7x4xi64>
// CHECK:         %[[UPPER:.+]] = stablehlo.compare LE, %[[ROWS]], %[[COLS]] : (tensor<2x3x7x4xi64>, tensor<2x3x7x4xi64>) -> tensor<2x3x7x4xi1>
// CHECK:         %[[R:.+]] = stablehlo.select %[[UPPER]], %[[OUT]], %[[ZERO]] : tensor<2x3x7x4xi1>, tensor<2x3x7x4xcomplex<f64>>
// CHECK:         return %[[Q]], %[[R]], %[[INFO]] : tensor<2x3x7x7xcomplex<f64>>, tensor<2x3x7x4xcomplex<f64>>, tensor<2x3xi64>
func.func @batched_tall_full(%arg0: tensor<2x3x7x4xcomplex<f64>>) -> (tensor<2x3x7x7xcomplex<f64>>, tensor<2x3x7x4xcomplex<f64>>, tensor<2x3xi64>) {
  %0:3 = enzymexla.linalg.qr %arg0 <{full = true}> : (tensor<2x3x7x4xcomplex<f64>>) -> (tensor<2x3x7x7xcomplex<f64>>, tensor<2x3x7x4xcomplex<f64>>, tensor<2x3xi64>)
  return %0#0, %0#1, %0#2 : tensor<2x3x7x7xcomplex<f64>>, tensor<2x3x7x4xcomplex<f64>>, tensor<2x3xi64>
}
