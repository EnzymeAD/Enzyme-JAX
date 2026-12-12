// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise=stablehlo=true --enzyme-hlo-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise=stablehlo=true --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect

// Verify that NONE of the forward or reverse-mode differentiated clamped
// gathers retain any `stablehlo.gather` or `stablehlo.scatter`.
// CHECK-NOT: stablehlo.gather
// CHECK-NOT: stablehlo.scatter

func.func @lower_clamp_1d(%x: tensor<5xf32>) -> tensor<5xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<5x1xi64>
  %sub = stablehlo.subtract %iota, %c1 : tensor<5x1xi64>
  %idx = stablehlo.maximum %sub, %c0 : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<5xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

func.func @upper_clamp_minor(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<4xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4xi64>
  %add = stablehlo.add %iota, %c1 : tensor<4xi64>
  %idx = stablehlo.minimum %add, %c3 : tensor<4xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [0],
      collapsed_slice_dims = [1],
      start_index_map = [1],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 2, 1>
  }> : (tensor<2x4xf32>, tensor<4xi64>) -> tensor<2x4xf32>
  return %g : tensor<2x4xf32>
}

func.func @double_clamp_strided(%x: tensor<6xf32>) -> tensor<6xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<6x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<6x1xi64>
  %c4 = stablehlo.constant dense<4> : tensor<6x1xi64>
  %mul = stablehlo.multiply %iota, %c2 : tensor<6x1xi64>
  %sub = stablehlo.subtract %mul, %c2 : tensor<6x1xi64>
  %idx = stablehlo.clamp %c1, %sub, %c4 : tensor<6x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<6xf32>, tensor<6x1xi64>) -> tensor<6xf32>
  return %g : tensor<6xf32>
}

func.func @neg_stride_clamp(%x: tensor<6xf32>) -> tensor<5xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<5x1xi64>
  %c4 = stablehlo.constant dense<4> : tensor<5x1xi64>
  %sub = stablehlo.subtract %c4, %iota : tensor<5x1xi64>
  %idx = stablehlo.maximum %sub, %c1 : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<6xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

func.func @multiaxis_2d(%x: tensor<3x3xf32>) -> tensor<3x3xf32> {
  %i = stablehlo.iota dim = 0 : tensor<3x3x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<3x3x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<3x3x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<3x3x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<3x3x1xi64>
  %im1 = stablehlo.subtract %i, %c1 : tensor<3x3x1xi64>
  %ci = stablehlo.maximum %im1, %c0 : tensor<3x3x1xi64>
  %jp1 = stablehlo.add %j, %c1 : tensor<3x3x1xi64>
  %cj = stablehlo.minimum %jp1, %c2 : tensor<3x3x1xi64>
  %idx = stablehlo.concatenate %ci, %cj, dim = 2 : (tensor<3x3x1xi64>, tensor<3x3x1xi64>) -> tensor<3x3x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      start_index_map = [0, 1],
      index_vector_dim = 2
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<3x3xf32>, tensor<3x3x2xi64>) -> tensor<3x3xf32>
  return %g : tensor<3x3xf32>
}

func.func @degenerate_const(%x: tensor<4xf32>) -> tensor<4xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %c5 = stablehlo.constant dense<5> : tensor<4x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4x1xi64>
  %add = stablehlo.add %iota, %c5 : tensor<4x1xi64>
  %lo = stablehlo.maximum %add, %c2 : tensor<4x1xi64>
  %idx = stablehlo.minimum %lo, %c2 : tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<4xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}

func.func @main() {
  // 1. Lower clamp 1D
  %x1 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0, 50.0]> : tensor<5xf32>
  %dy1 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0]> : tensor<5xf32>
  %r1:2 = enzyme.autodiff @lower_clamp_1d(%x1, %dy1) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<5xf32>, tensor<5xf32>) -> (tensor<5xf32>, tensor<5xf32>)
  %ey1 = stablehlo.constant dense<[10.0, 10.0, 20.0, 30.0, 40.0]> : tensor<5xf32>
  %edx1 = stablehlo.constant dense<[3.0, 3.0, 4.0, 5.0, 0.0]> : tensor<5xf32>
  check.expect_almost_eq %r1#0, %ey1 : tensor<5xf32>
  check.expect_almost_eq %r1#1, %edx1 : tensor<5xf32>

  // 2. Upper clamp minor axis
  %x2 = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]]> : tensor<2x4xf32>
  %dy2 = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]> : tensor<2x4xf32>
  %r2:2 = enzyme.autodiff @upper_clamp_minor(%x2, %dy2) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<2x4xf32>, tensor<2x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>)
  %ey2 = stablehlo.constant dense<[[2.0, 3.0, 4.0, 4.0], [20.0, 30.0, 40.0, 40.0]]> : tensor<2x4xf32>
  %edx2 = stablehlo.constant dense<[[0.0, 1.0, 2.0, 7.0], [0.0, 5.0, 6.0, 15.0]]> : tensor<2x4xf32>
  check.expect_almost_eq %r2#0, %ey2 : tensor<2x4xf32>
  check.expect_almost_eq %r2#1, %edx2 : tensor<2x4xf32>

  // 3. Double clamp strided
  %x3 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]> : tensor<6xf32>
  %dy3 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]> : tensor<6xf32>
  %r3:2 = enzyme.autodiff @double_clamp_strided(%x3, %dy3) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<6xf32>, tensor<6xf32>) -> (tensor<6xf32>, tensor<6xf32>)
  %ey3 = stablehlo.constant dense<[20.0, 20.0, 30.0, 50.0, 50.0, 50.0]> : tensor<6xf32>
  %edx3 = stablehlo.constant dense<[0.0, 3.0, 3.0, 0.0, 15.0, 0.0]> : tensor<6xf32>
  check.expect_almost_eq %r3#0, %ey3 : tensor<6xf32>
  check.expect_almost_eq %r3#1, %edx3 : tensor<6xf32>

  // 4. Negative stride with clamp
  %x4 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]> : tensor<6xf32>
  %dy4 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0]> : tensor<5xf32>
  %r4:2 = enzyme.autodiff @neg_stride_clamp(%x4, %dy4) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<6xf32>, tensor<5xf32>) -> (tensor<5xf32>, tensor<6xf32>)
  %ey4 = stablehlo.constant dense<[50.0, 40.0, 30.0, 20.0, 20.0]> : tensor<5xf32>
  %edx4 = stablehlo.constant dense<[0.0, 9.0, 3.0, 2.0, 1.0, 0.0]> : tensor<6xf32>
  check.expect_almost_eq %r4#0, %ey4 : tensor<5xf32>
  check.expect_almost_eq %r4#1, %edx4 : tensor<6xf32>

  // 5. Multi-axis 2D clamp
  %x5 = stablehlo.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]> : tensor<3x3xf32>
  %dy5 = stablehlo.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]> : tensor<3x3xf32>
  %r5:2 = enzyme.autodiff @multiaxis_2d(%x5, %dy5) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<3x3xf32>, tensor<3x3xf32>) -> (tensor<3x3xf32>, tensor<3x3xf32>)
  %ey5 = stablehlo.constant dense<[[2.0, 3.0, 3.0], [2.0, 3.0, 3.0], [5.0, 6.0, 6.0]]> : tensor<3x3xf32>
  %edx5 = stablehlo.constant dense<[[0.0, 5.0, 16.0], [0.0, 7.0, 17.0], [0.0, 0.0, 0.0]]> : tensor<3x3xf32>
  check.expect_almost_eq %r5#0, %ey5 : tensor<3x3xf32>
  check.expect_almost_eq %r5#1, %edx5 : tensor<3x3xf32>

  // 6. Degenerate constant clamp
  %x6 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf32>
  %dy6 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %r6:2 = enzyme.autodiff @degenerate_const(%x6, %dy6) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_active>]
  }> : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
  %ey6 = stablehlo.constant dense<[30.0, 30.0, 30.0, 30.0]> : tensor<4xf32>
  %edx6 = stablehlo.constant dense<[0.0, 0.0, 10.0, 0.0]> : tensor<4xf32>
  check.expect_almost_eq %r6#0, %ey6 : tensor<4xf32>
  check.expect_almost_eq %r6#1, %edx6 : tensor<4xf32>

  func.return
}
