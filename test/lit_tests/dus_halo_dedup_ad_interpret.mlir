// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise | stablehlo-translate - --interpret
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dead_dus_write_elim" --transform-interpreter --enzyme-hlo-remove-transform --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-generate-td="patterns=dead_dus_write_elim" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect

// Bit-exact reverse-mode AD equivalence check via stablehlo-translate
// --interpret: applying dead_dus_write_elim before and after Enzyme reverse AD
// produces bit-identical primal loss and gradient tensors (check.expect_eq).

func.func private @halo_stencil_loss(%x: tensor<4x4xf32>) -> tensor<f32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %zero = stablehlo.constant dense<0.0> : tensor<f32>

  // First halo fill (overwritten before being read).
  %w1 = stablehlo.slice %x [1:3, 1:2] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %e1 = stablehlo.slice %x [1:3, 2:3] : (tensor<4x4xf32>) -> tensor<2x1xf32>
  %d1 = stablehlo.dynamic_update_slice %x, %w1, %c1, %c0 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %e1, %c1, %c3 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %s1 = stablehlo.slice %d2 [1:2, 0:4] : (tensor<4x4xf32>) -> tensor<1x4xf32>
  %n1 = stablehlo.slice %d2 [2:3, 0:4] : (tensor<4x4xf32>) -> tensor<1x4xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %s1, %c0, %c0 : (tensor<4x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d4 = stablehlo.dynamic_update_slice %d3, %n1, %c3, %c0 : (tensor<4x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>

  // Interior update (does not read halos) followed by second halo fill.
  %int = stablehlo.slice %d4 [1:3, 1:3] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %int_sq = stablehlo.multiply %int, %int : tensor<2x2xf32>
  %di = stablehlo.dynamic_update_slice %d4, %int_sq, %c1, %c1 : (tensor<4x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>

  %w2 = stablehlo.slice %int_sq [0:2, 0:1] : (tensor<2x2xf32>) -> tensor<2x1xf32>
  %e2 = stablehlo.slice %int_sq [0:2, 1:2] : (tensor<2x2xf32>) -> tensor<2x1xf32>
  %d5 = stablehlo.dynamic_update_slice %di, %w2, %c1, %c0 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d6 = stablehlo.dynamic_update_slice %d5, %e2, %c1, %c3 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %s2 = stablehlo.slice %d6 [1:2, 0:4] : (tensor<4x4xf32>) -> tensor<1x4xf32>
  %n2 = stablehlo.slice %d6 [2:3, 0:4] : (tensor<4x4xf32>) -> tensor<1x4xf32>
  %d7 = stablehlo.dynamic_update_slice %d6, %s2, %c0, %c0 : (tensor<4x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d8 = stablehlo.dynamic_update_slice %d7, %n2, %c3, %c0 : (tensor<4x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>

  %loss = stablehlo.reduce(%d8 init: %zero) applies stablehlo.add across dimensions = [0, 1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<f32>
  return %loss : tensor<f32>
}

func.func @main() {
  %x = stablehlo.constant dense<[
    [1.0,  2.0,  3.0,  4.0],
    [5.0,  6.0,  7.0,  8.0],
    [9.0,  10.0, 11.0, 12.0],
    [13.0, 14.0, 15.0, 16.0]
  ]> : tensor<4x4xf32>
  %dloss = stablehlo.constant dense<1.0> : tensor<f32>

  %rev:2 = enzyme.autodiff @halo_stencil_loss(%x, %dloss) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_active>]
  }> : (tensor<4x4xf32>, tensor<f32>) -> (tensor<f32>, tensor<4x4xf32>)

  // Every interior entry (6, 7, 10, 11) appears 4 times in %d8 (once in
  // interior, twice in adjacent edge halos, once in corner):
  // loss = 4 * (6^2 + 7^2 + 10^2 + 11^2) = 4 * 306 = 1224.0
  // dloss/dx[i,j] = 8 * x[i,j] for interior (1..2, 1..2), 0 elsewhere.
  %exp_loss = stablehlo.constant dense<1224.0> : tensor<f32>
  %exp_grad = stablehlo.constant dense<[
    [0.0, 0.0,  0.0,  0.0],
    [0.0, 48.0, 56.0, 0.0],
    [0.0, 80.0, 88.0, 0.0],
    [0.0, 0.0,  0.0,  0.0]
  ]> : tensor<4x4xf32>
  check.expect_eq %rev#0, %exp_loss : tensor<f32>
  check.expect_eq %rev#1, %exp_grad : tensor<4x4xf32>
  return
}
