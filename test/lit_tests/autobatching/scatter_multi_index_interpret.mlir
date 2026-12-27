// RUN: enzymexlamlir-opt --enzyme-hlo-opt="enable_auto_batching_passes=true" %s | FileCheck %s
// RUN: stablehlo-translate %s --interpret
// RUN: enzymexlamlir-opt --enzyme-hlo-opt="enable_auto_batching_passes=true" %s | stablehlo-translate - --interpret

// End-to-end numerical verification of multi-index scatter lowering, including
// dynamic_update_slice out-of-bounds clamping semantics on runtime indirect and
// invariant start indices.

// CHECK-LABEL: func.func @pair
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.scatter
func.func @pair(%y: tensor<2x2xf64>, %x: tensor<4xf64>) -> tensor<2x2xf64> {
  %c0_i64 = stablehlo.constant dense<0> : tensor<i64>
  %c1_i64 = stablehlo.constant dense<1> : tensor<i64>
  %c4_i64 = stablehlo.constant dense<4> : tensor<i64>
  %c1_i32 = stablehlo.constant dense<1> : tensor<i32>
  %a = stablehlo.constant dense<[2, 1, 2, 1]> : tensor<4xi64>
  %b = stablehlo.constant dense<[1, 1, 2, 2]> : tensor<4xi64>
  %res:2 = stablehlo.while(%iv = %c0_i64, %out = %y) : tensor<i64>, tensor<2x2xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4_i64 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1_i64 : tensor<i64>
      %src_idx = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %src_idx, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %src_idx, sizes = [1] : (tensor<4xi64>, tensor<i32>) -> tensor<1xi64>
      %a64 = stablehlo.reshape %as : (tensor<1xi64>) -> tensor<i64>
      %a32 = stablehlo.convert %a64 : (tensor<i64>) -> tensor<i32>
      %ai = stablehlo.subtract %a32, %c1_i32 : tensor<i32>
      %bs = stablehlo.dynamic_slice %b, %src_idx, sizes = [1] : (tensor<4xi64>, tensor<i32>) -> tensor<1xi64>
      %b64 = stablehlo.reshape %bs : (tensor<1xi64>) -> tensor<i64>
      %b32 = stablehlo.convert %b64 : (tensor<i64>) -> tensor<i32>
      %bi = stablehlo.subtract %b32, %c1_i32 : tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %bi : (tensor<2x2xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<2x2xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<2x2xf64>
    }
  return %res#1 : tensor<2x2xf64>
}

// CHECK-LABEL: func.func @column_traced
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.clamp
// CHECK: stablehlo.scatter
func.func @column_traced(%y: tensor<4x4xf64>, %x: tensor<4xf64>, %a: tensor<4xi32>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %iv32 : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}

// CHECK-LABEL: func.func @invar_nonzero
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.clamp
// CHECK: stablehlo.scatter
func.func @invar_nonzero(%y: tensor<4x4xf64>, %x: tensor<4xf64>, %k: tensor<i32>) -> tensor<4x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %a = stablehlo.constant dense<[2, 0, 3, 1]> : tensor<4xi32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x4xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %xv = stablehlo.dynamic_slice %x, %iv32, sizes = [1] : (tensor<4xf64>, tensor<i32>) -> tensor<1xf64>
      %upd = stablehlo.reshape %xv : (tensor<1xf64>) -> tensor<1x1xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %k : (tensor<4x4xf64>, tensor<1x1xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x4xf64>
    }
  return %res#1 : tensor<4x4xf64>
}

// CHECK-LABEL: func.func @reverse_strided_tiled
// CHECK-NOT: stablehlo.while
// CHECK: stablehlo.clamp
// CHECK: stablehlo.scatter
func.func @reverse_strided_tiled(%y: tensor<4x6xf64>, %x: tensor<3x2xf64>, %a: tensor<3xi32>) -> tensor<4x6xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c0_i32 = stablehlo.constant dense<0> : tensor<i32>
  %c2_i32 = stablehlo.constant dense<2> : tensor<i32>
  %c4_i32 = stablehlo.constant dense<4> : tensor<i32>
  %res:2 = stablehlo.while(%iv = %c0, %out = %y) : tensor<i64>, tensor<4x6xf64>
    cond {
      %cond = stablehlo.compare LT, %iv, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next = stablehlo.add %iv, %c1 : tensor<i64>
      %iv32 = stablehlo.convert %iv : (tensor<i64>) -> tensor<i32>
      %upd = stablehlo.dynamic_slice %x, %iv32, %c0_i32, sizes = [1, 2] : (tensor<3x2xf64>, tensor<i32>, tensor<i32>) -> tensor<1x2xf64>
      %as = stablehlo.dynamic_slice %a, %iv32, sizes = [1] : (tensor<3xi32>, tensor<i32>) -> tensor<1xi32>
      %ai = stablehlo.reshape %as : (tensor<1xi32>) -> tensor<i32>
      %two_n = stablehlo.multiply %iv32, %c2_i32 : tensor<i32>
      %col = stablehlo.subtract %c4_i32, %two_n : tensor<i32>
      %new_out = stablehlo.dynamic_update_slice %out, %upd, %ai, %col : (tensor<4x6xf64>, tensor<1x2xf64>, tensor<i32>, tensor<i32>) -> tensor<4x6xf64>
      stablehlo.return %next, %new_out : tensor<i64>, tensor<4x6xf64>
    }
  return %res#1 : tensor<4x6xf64>
}

func.func @main() {
  %y2 = stablehlo.constant dense<0.0> : tensor<2x2xf64>
  %x4 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf64>
  %r_pair = func.call @pair(%y2, %x4) : (tensor<2x2xf64>, tensor<4xf64>) -> tensor<2x2xf64>
  check.expect_eq_const %r_pair, dense<[[20.0, 40.0], [10.0, 30.0]]> : tensor<2x2xf64>

  %y4 = stablehlo.constant dense<0.0> : tensor<4x4xf64>
  %x4b = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf64>
  %a_oob = stablehlo.constant dense<[-5, 1, 99, 2]> : tensor<4xi32>
  %r_col = func.call @column_traced(%y4, %x4b, %a_oob) : (tensor<4x4xf64>, tensor<4xf64>, tensor<4xi32>) -> tensor<4x4xf64>
  check.expect_eq_const %r_col, dense<[
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 2.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 4.0],
    [0.0, 0.0, 3.0, 0.0]
  ]> : tensor<4x4xf64>

  %k1 = stablehlo.constant dense<1> : tensor<i32>
  %r_inv1 = func.call @invar_nonzero(%y4, %x4, %k1) : (tensor<4x4xf64>, tensor<4xf64>, tensor<i32>) -> tensor<4x4xf64>
  check.expect_eq_const %r_inv1, dense<[
    [0.0, 20.0, 0.0, 0.0],
    [0.0, 40.0, 0.0, 0.0],
    [0.0, 10.0, 0.0, 0.0],
    [0.0, 30.0, 0.0, 0.0]
  ]> : tensor<4x4xf64>

  %k10 = stablehlo.constant dense<10> : tensor<i32>
  %r_inv10 = func.call @invar_nonzero(%y4, %x4, %k10) : (tensor<4x4xf64>, tensor<4xf64>, tensor<i32>) -> tensor<4x4xf64>
  check.expect_eq_const %r_inv10, dense<[
    [0.0, 0.0, 0.0, 20.0],
    [0.0, 0.0, 0.0, 40.0],
    [0.0, 0.0, 0.0, 10.0],
    [0.0, 0.0, 0.0, 30.0]
  ]> : tensor<4x4xf64>

  %y46 = stablehlo.constant dense<0.0> : tensor<4x6xf64>
  %x32 = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf64>
  %a3 = stablehlo.constant dense<[-3, 1, 99]> : tensor<3xi32>
  %r_rev = func.call @reverse_strided_tiled(%y46, %x32, %a3) : (tensor<4x6xf64>, tensor<3x2xf64>, tensor<3xi32>) -> tensor<4x6xf64>
  check.expect_eq_const %r_rev, dense<[
    [0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
    [0.0, 0.0, 3.0, 4.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [5.0, 6.0, 0.0, 0.0, 0.0, 0.0]
  ]> : tensor<4x6xf64>
  return
}
