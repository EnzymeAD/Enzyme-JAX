// RUN: enzymexlamlir-opt %s --enzyme-batch | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-batch --enzyme | FileCheck %s --check-prefix=AD

// `stablehlo.triangular_solve` natively takes leading batch dimensions with no
// attribute changes, batched via `LeadingBatchOpInterface` (preserving
// inherent properties and discardable attributes; see #152).
module {
  func.func private @ts_ll(%A: tensor<2x2xf64>, %b: tensor<2x1xf64>) -> tensor<2x1xf64> {
    %x = "stablehlo.triangular_solve"(%A, %b) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = true}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    return %x : tensor<2x1xf64>
  }

  func.func private @ts_ru_t(%A: tensor<2x2xf64>, %b: tensor<3x2xf64>) -> tensor<3x2xf64> {
    %x = "stablehlo.triangular_solve"(%A, %b) <{left_side = false, lower = false, transpose_a = #stablehlo<transpose TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<3x2xf64>) -> tensor<3x2xf64>
    return %x : tensor<3x2xf64>
  }

  func.func private @ts_complex_adj(%A: tensor<2x2xcomplex<f64>>, %b: tensor<2x1xcomplex<f64>>) -> tensor<2x1xcomplex<f64>> {
    %x = "stablehlo.triangular_solve"(%A, %b) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose ADJOINT>, unit_diagonal = false}> : (tensor<2x2xcomplex<f64>>, tensor<2x1xcomplex<f64>>) -> tensor<2x1xcomplex<f64>>
    return %x : tensor<2x1xcomplex<f64>>
  }

  func.func private @ts_batched_attr(%A: tensor<3x2x2xf64>, %b: tensor<3x2x4xf64>) -> tensor<3x2x4xf64> {
    %x = "stablehlo.triangular_solve"(%A, %b) <{left_side = true, lower = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> {foo = "bar"} : (tensor<3x2x2xf64>, tensor<3x2x4xf64>) -> tensor<3x2x4xf64>
    return %x : tensor<3x2x4xf64>
  }

  func.func private @ts_dyn(%A: tensor<?x?xf64>, %b: tensor<?x?xf64>) -> tensor<?x?xf64> {
    %x = "stablehlo.triangular_solve"(%A, %b) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<?x?xf64>, tensor<?x?xf64>) -> tensor<?x?xf64>
    return %x : tensor<?x?xf64>
  }

  func.func private @ts_fwd(%A: tensor<2x2xf64>, %dA: tensor<2x2xf64>, %b: tensor<2x1xf64>, %db: tensor<2x1xf64>) -> (tensor<2x1xf64>, tensor<2x1xf64>) {
    %0:2 = enzyme.fwddiff @ts_ll(%A, %dA, %b, %db) <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dup>], width = 1 : i64}> : (tensor<2x2xf64>, tensor<2x2xf64>, tensor<2x1xf64>, tensor<2x1xf64>) -> (tensor<2x1xf64>, tensor<2x1xf64>)
    return %0#0, %0#1 : tensor<2x1xf64>, tensor<2x1xf64>
  }

  func.func @main(
      %a: tensor<4x2x2xf64>, %b: tensor<4x2x1xf64>,
      %a2: tensor<2x3x2x2xf64>, %b2: tensor<2x3x3x2xf64>,
      %ac: tensor<4x2x2xcomplex<f64>>, %bc: tensor<4x2x1xcomplex<f64>>,
      %ab: tensor<5x3x2x2xf64>, %bb: tensor<5x3x2x4xf64>,
      %ad: tensor<4x?x?xf64>, %bd: tensor<4x?x?xf64>,
      %a0: tensor<0x2x2xf64>, %b0: tensor<0x2x1xf64>,
      %ae: tensor<2x2xf64>, %be: tensor<2x1xf64>) -> (
      tensor<4x2x1xf64>, tensor<2x3x3x2xf64>, tensor<4x2x1xcomplex<f64>>,
      tensor<5x3x2x4xf64>, tensor<4x?x?xf64>, tensor<0x2x1xf64>,
      tensor<2x1xf64>, tensor<4x2x1xf64>) {
    %0 = enzyme.batch @ts_ll(%a, %b) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>, tensor<4x2x1xf64>) -> tensor<4x2x1xf64>
    %1 = enzyme.batch @ts_ru_t(%a2, %b2) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x2x2xf64>, tensor<2x3x3x2xf64>) -> tensor<2x3x3x2xf64>
    %2 = enzyme.batch @ts_complex_adj(%ac, %bc) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xcomplex<f64>>, tensor<4x2x1xcomplex<f64>>) -> tensor<4x2x1xcomplex<f64>>
    %3 = enzyme.batch @ts_batched_attr(%ab, %bb) <{batch_shape = array<i64: 5>}> : (tensor<5x3x2x2xf64>, tensor<5x3x2x4xf64>) -> tensor<5x3x2x4xf64>
    %4 = enzyme.batch @ts_dyn(%ad, %bd) <{batch_shape = array<i64: 4>}> : (tensor<4x?x?xf64>, tensor<4x?x?xf64>) -> tensor<4x?x?xf64>
    %5 = enzyme.batch @ts_ll(%a0, %b0) <{batch_shape = array<i64: 0>}> : (tensor<0x2x2xf64>, tensor<0x2x1xf64>) -> tensor<0x2x1xf64>
    %6 = enzyme.batch @ts_ll(%ae, %be) <{batch_shape = array<i64>}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    %7:2 = enzyme.batch @ts_fwd(%a, %a, %b, %b) <{batch_shape = array<i64: 4>}> : (tensor<4x2x2xf64>, tensor<4x2x2xf64>, tensor<4x2x1xf64>, tensor<4x2x1xf64>) -> (tensor<4x2x1xf64>, tensor<4x2x1xf64>)
    return %0, %1, %2, %3, %4, %5, %6, %7#1 : tensor<4x2x1xf64>, tensor<2x3x3x2xf64>, tensor<4x2x1xcomplex<f64>>, tensor<5x3x2x4xf64>, tensor<4x?x?xf64>, tensor<0x2x1xf64>, tensor<2x1xf64>, tensor<4x2x1xf64>
  }
}

// CHECK-LABEL: func.func private @batched_ts_ll(%arg0: tensor<4x2x2xf64>, %arg1: tensor<4x2x1xf64>) -> tensor<4x2x1xf64> {
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = true}> : (tensor<4x2x2xf64>, tensor<4x2x1xf64>) -> tensor<4x2x1xf64>
// CHECK-NEXT:    return %[[R]] : tensor<4x2x1xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_ts_ru_t(%arg0: tensor<2x3x2x2xf64>, %arg1: tensor<2x3x3x2xf64>) -> tensor<2x3x3x2xf64> {
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = false, lower = false, transpose_a = #stablehlo<transpose TRANSPOSE>, unit_diagonal = false}> : (tensor<2x3x2x2xf64>, tensor<2x3x3x2xf64>) -> tensor<2x3x3x2xf64>
// CHECK-NEXT:    return %[[R]] : tensor<2x3x3x2xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_ts_complex_adj(%arg0: tensor<4x2x2xcomplex<f64>>, %arg1: tensor<4x2x1xcomplex<f64>>) -> tensor<4x2x1xcomplex<f64>> {
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose ADJOINT>, unit_diagonal = false}> : (tensor<4x2x2xcomplex<f64>>, tensor<4x2x1xcomplex<f64>>) -> tensor<4x2x1xcomplex<f64>>
// CHECK-NEXT:    return %[[R]] : tensor<4x2x1xcomplex<f64>>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_ts_batched_attr(%arg0: tensor<5x3x2x2xf64>, %arg1: tensor<5x3x2x4xf64>) -> tensor<5x3x2x4xf64> {
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = true, lower = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> {foo = "bar"} : (tensor<5x3x2x2xf64>, tensor<5x3x2x4xf64>) -> tensor<5x3x2x4xf64>
// CHECK-NEXT:    return %[[R]] : tensor<5x3x2x4xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_ts_dyn(%arg0: tensor<4x?x?xf64>, %arg1: tensor<4x?x?xf64>) -> tensor<4x?x?xf64> {
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<4x?x?xf64>, tensor<4x?x?xf64>) -> tensor<4x?x?xf64>
// CHECK-NEXT:    return %[[R]] : tensor<4x?x?xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_ts_ll_0(%arg0: tensor<0x2x2xf64>, %arg1: tensor<0x2x1xf64>) -> tensor<0x2x1xf64> {
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = true}> : (tensor<0x2x2xf64>, tensor<0x2x1xf64>) -> tensor<0x2x1xf64>
// CHECK-NEXT:    return %[[R]] : tensor<0x2x1xf64>
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @batched_ts_ll_1(%arg0: tensor<2x2xf64>, %arg1: tensor<2x1xf64>) -> tensor<2x1xf64> {
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = true}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
// CHECK-NEXT:    return %[[R]] : tensor<2x1xf64>
// CHECK-NEXT:  }

// AD-LABEL: func.func private @fwddiffebatched_ts_ll(
// AD-NOT:     enzyme.fwddiff
