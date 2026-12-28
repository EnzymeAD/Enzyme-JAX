// RUN: enzymexlamlir-opt %s --enzyme --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --verify-each=0 | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --verify-each=0 | stablehlo-translate - --interpret

// Issue #4348: constant indices with -1 OOB (only lower-bound GE 0 emitted).
func.func private @store_oob(%u: tensor<3xf64>, %w: tensor<4xf64>) -> tensor<f64> {
  %zero = stablehlo.constant dense<0.0> : tensor<f64>
  %y0 = stablehlo.constant dense<0.0> : tensor<4xf64>
  %i = stablehlo.constant dense<[[1], [-1], [3]]> : tensor<3x1xi64>
  %y = "stablehlo.scatter"(%y0, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<4xf64>, tensor<3x1xi64>, tensor<3xf64>) -> tensor<4xf64>
  %p = stablehlo.multiply %y, %w : tensor<4xf64>
  %s = stablehlo.reduce(%p init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<f64>
  return %s : tensor<f64>
}

// Dynamic OOB indices across sub (negate before select) and mul, tested with
// NaN/Inf at clamped positions.
func.func private @sub_oob(%x: tensor<4xf64>, %u: tensor<4xf64>, %i: tensor<4x1xi64>) -> tensor<4xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %r = stablehlo.subtract %a, %b : tensor<f64>
    stablehlo.return %r : tensor<f64>
  }) : (tensor<4xf64>, tensor<4x1xi64>, tensor<4xf64>) -> tensor<4xf64>
  return %y : tensor<4xf64>
}

func.func private @mul_oob(%x: tensor<4xf64>, %u: tensor<4xf64>, %i: tensor<4x1xi64>) -> tensor<4xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = true}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %r = stablehlo.multiply %a, %b : tensor<f64>
    stablehlo.return %r : tensor<f64>
  }) : (tensor<4xf64>, tensor<4x1xi64>, tensor<4xf64>) -> tensor<4xf64>
  return %y : tensor<4xf64>
}

// Multi-component indices, non-trailing index_vector_dim, non-unit window.
func.func private @window_2d_oob(%x: tensor<3x4xf64>, %u: tensor<4x2xf64>, %i: tensor<2x4xi64>) -> tensor<3x4xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 0>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %r = stablehlo.add %a, %b : tensor<f64>
    stablehlo.return %r : tensor<f64>
  }) : (tensor<3x4xf64>, tensor<2x4xi64>, tensor<4x2xf64>) -> tensor<3x4xf64>
  return %y : tensor<3x4xf64>
}

// Unsigned (ui64 UINT64_MAX) and narrow (i8/ui8 into dim 300) index types.
func.func private @ui64_oob(%x: tensor<5xf64>, %u: tensor<2x2xf64>, %i: tensor<2xui64>) -> tensor<5xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<5xf64>, tensor<2xui64>, tensor<2x2xf64>) -> tensor<5xf64>
  return %y : tensor<5xf64>
}

func.func private @i8_wide_dim(%x: tensor<300x10xf64>, %u: tensor<4xf64>, %i: tensor<4x2xi8>) -> tensor<300x10xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<300x10xf64>, tensor<4x2xi8>, tensor<4xf64>) -> tensor<300x10xf64>
  return %y : tensor<300x10xf64>
}

func.func private @ui8_wide_dim(%x: tensor<300xf64>, %u: tensor<2xf64>, %i: tensor<2x1xui8>) -> tensor<300xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<300xf64>, tensor<2x1xui8>, tensor<2xf64>) -> tensor<300xf64>
  return %y : tensor<300xf64>
}

// enzymexla.inbounds elision, zero-sized input, complex batched, 0-D scalar idx.
func.func private @inbounds_attr(%x: tensor<4xf64>, %u: tensor<3xf64>, %i: tensor<3x1xi64>) -> tensor<4xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) {enzymexla.inbounds} : (tensor<4xf64>, tensor<3x1xi64>, tensor<3xf64>) -> tensor<4xf64>
  return %y : tensor<4xf64>
}

func.func private @zero_input(%x: tensor<0xf64>, %u: tensor<3xf64>, %i: tensor<3x1xi64>) -> tensor<0xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<0xf64>, tensor<3x1xi64>, tensor<3xf64>) -> tensor<0xf64>
  return %y : tensor<0xf64>
}

func.func private @complex_batched_oob(%x: tensor<2x4xcomplex<f64>>, %u: tensor<2x3xcomplex<f64>>, %i: tensor<2x3x1xi64>) -> tensor<2x4xcomplex<f64>> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [1], input_batching_dims = [0], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<complex<f64>>, %b: tensor<complex<f64>>):
    stablehlo.return %b : tensor<complex<f64>>
  }) : (tensor<2x4xcomplex<f64>>, tensor<2x3x1xi64>, tensor<2x3xcomplex<f64>>) -> tensor<2x4xcomplex<f64>>
  return %y : tensor<2x4xcomplex<f64>>
}

func.func private @scalar_idx_oob(%x: tensor<4x2xf64>, %u: tensor<2xf64>, %i: tensor<i64>) -> tensor<4x2xf64> {
  %y = "stablehlo.scatter"(%x, %i, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<4x2xf64>, tensor<i64>, tensor<2xf64>) -> tensor<4x2xf64>
  return %y : tensor<4x2xf64>
}

func.func @main() {
  %one = stablehlo.constant dense<1.0> : tensor<f64>
  %u3 = stablehlo.constant dense<1.0> : tensor<3xf64>
  %w4 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf64>
  %d0 = enzyme.autodiff @store_oob(%u3, %w4, %one) <{activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<3xf64>, tensor<4xf64>, tensor<f64>) -> tensor<3xf64>
  check.expect_almost_eq_const %d0, dense<[20.0, 0.0, 40.0]> : tensor<3xf64>

  %x4 = stablehlo.constant dense<[2.0, 3.0, 5.0, 7.0]> : tensor<4xf64>
  %u4 = stablehlo.constant dense<1.0> : tensor<4xf64>
  %i4 = stablehlo.constant dense<[[-1], [1], [2], [4]]> : tensor<4x1xi64>
  %dy_nan = stablehlo.constant dense<[0x7FF8000000000000, 20.0, 30.0, 0x7FF0000000000000]> : tensor<4xf64>
  %dsub = enzyme.autodiff @sub_oob(%x4, %u4, %i4, %dy_nan) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<4xf64>, tensor<4xf64>, tensor<4x1xi64>, tensor<4xf64>) -> tensor<4xf64>
  check.expect_almost_eq_const %dsub, dense<[0.0, -20.0, -30.0, 0.0]> : tensor<4xf64>
  %dmul_x, %dmul_u = enzyme.autodiff @mul_oob(%x4, %u4, %i4, %dy_nan) <{activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<4xf64>, tensor<4xf64>, tensor<4x1xi64>, tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>)
  check.expect_almost_eq_const %dmul_u, dense<[0.0, 60.0, 150.0, 0.0]> : tensor<4xf64>

  %x3x4 = stablehlo.constant dense<0.0> : tensor<3x4xf64>
  %u4x2 = stablehlo.constant dense<1.0> : tensor<4x2xf64>
  %i2x4 = stablehlo.constant dense<[[1, 2, 0, -1], [0, 2, 3, 1]]> : tensor<2x4xi64>
  %dy3x4 = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]> : tensor<3x4xf64>
  %dwin = enzyme.autodiff @window_2d_oob(%x3x4, %u4x2, %i2x4, %dy3x4) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<3x4xf64>, tensor<4x2xf64>, tensor<2x4xi64>, tensor<3x4xf64>) -> tensor<4x2xf64>
  check.expect_almost_eq_const %dwin, dense<[[5.0, 6.0], [11.0, 12.0], [0.0, 0.0], [0.0, 0.0]]> : tensor<4x2xf64>

  %x5 = stablehlo.constant dense<0.0> : tensor<5xf64>
  %u2x2 = stablehlo.constant dense<1.0> : tensor<2x2xf64>
  %i64 = stablehlo.constant dense<[1, 18446744073709551615]> : tensor<2xui64>
  %dy5 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0, 50.0]> : tensor<5xf64>
  %du64 = enzyme.autodiff @ui64_oob(%x5, %u2x2, %i64, %dy5) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<5xf64>, tensor<2x2xf64>, tensor<2xui64>, tensor<5xf64>) -> tensor<2x2xf64>
  check.expect_almost_eq_const %du64, dense<[[20.0, 30.0], [0.0, 0.0]]> : tensor<2x2xf64>

  %x300x10 = stablehlo.constant dense<0.0> : tensor<300x10xf64>
  %i8 = stablehlo.constant dense<[[127, 9], [127, 10], [-1, 5], [0, -1]]> : tensor<4x2xi8>
  %dy300x10 = stablehlo.constant dense<7.0> : tensor<300x10xf64>
  %di8 = enzyme.autodiff @i8_wide_dim(%x300x10, %u4, %i8, %dy300x10) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<300x10xf64>, tensor<4xf64>, tensor<4x2xi8>, tensor<300x10xf64>) -> tensor<4xf64>
  check.expect_almost_eq_const %di8, dense<[7.0, 0.0, 0.0, 0.0]> : tensor<4xf64>

  %x300 = stablehlo.constant dense<0.0> : tensor<300xf64>
  %u2 = stablehlo.constant dense<1.0> : tensor<2xf64>
  %ui8 = stablehlo.constant dense<[[0], [255]]> : tensor<2x1xui8>
  %dy300 = stablehlo.constant dense<5.0> : tensor<300xf64>
  %dui8 = enzyme.autodiff @ui8_wide_dim(%x300, %u2, %ui8, %dy300) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<300xf64>, tensor<2xf64>, tensor<2x1xui8>, tensor<300xf64>) -> tensor<2xf64>
  check.expect_almost_eq_const %dui8, dense<[5.0, 5.0]> : tensor<2xf64>

  %i3 = stablehlo.constant dense<[[0], [1], [2]]> : tensor<3x1xi64>
  %dinb = enzyme.autodiff @inbounds_attr(%x4, %u3, %i3, %w4) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<4xf64>, tensor<3xf64>, tensor<3x1xi64>, tensor<4xf64>) -> tensor<3xf64>
  check.expect_almost_eq_const %dinb, dense<[10.0, 20.0, 30.0]> : tensor<3xf64>

  %x0 = stablehlo.constant dense<> : tensor<0xf64>
  %dz = enzyme.autodiff @zero_input(%x0, %u3, %i3, %x0) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<0xf64>, tensor<3xf64>, tensor<3x1xi64>, tensor<0xf64>) -> tensor<3xf64>
  check.expect_almost_eq_const %dz, dense<[0.0, 0.0, 0.0]> : tensor<3xf64>

  %xc = stablehlo.constant dense<(0.0, 0.0)> : tensor<2x4xcomplex<f64>>
  %uc = stablehlo.constant dense<(1.0, 0.0)> : tensor<2x3xcomplex<f64>>
  %ic = stablehlo.constant dense<[[[1], [-1], [3]], [[4], [0], [2]]]> : tensor<2x3x1xi64>
  %dyc = stablehlo.constant dense<[[(1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)], [(9.0, 10.0), (11.0, 12.0), (13.0, 14.0), (15.0, 16.0)]]> : tensor<2x4xcomplex<f64>>
  %dc = enzyme.autodiff @complex_batched_oob(%xc, %uc, %ic, %dyc) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<2x4xcomplex<f64>>, tensor<2x3xcomplex<f64>>, tensor<2x3x1xi64>, tensor<2x4xcomplex<f64>>) -> tensor<2x3xcomplex<f64>>
  check.expect_almost_eq_const %dc, dense<[[(3.0, 4.0), (0.0, 0.0), (7.0, 8.0)], [(0.0, 0.0), (9.0, 10.0), (13.0, 14.0)]]> : tensor<2x3xcomplex<f64>>

  %x4x2 = stablehlo.constant dense<0.0> : tensor<4x2xf64>
  %dy4x2 = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]> : tensor<4x2xf64>
  %iok = stablehlo.constant dense<2> : tensor<i64>
  %ioob = stablehlo.constant dense<-1> : tensor<i64>
  %ds1 = enzyme.autodiff @scalar_idx_oob(%x4x2, %u2, %iok, %dy4x2) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<4x2xf64>, tensor<2xf64>, tensor<i64>, tensor<4x2xf64>) -> tensor<2xf64>
  check.expect_almost_eq_const %ds1, dense<[5.0, 6.0]> : tensor<2xf64>
  %ds2 = enzyme.autodiff @scalar_idx_oob(%x4x2, %u2, %ioob, %dy4x2) <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (tensor<4x2xf64>, tensor<2xf64>, tensor<i64>, tensor<4x2xf64>) -> tensor<2xf64>
  check.expect_almost_eq_const %ds2, dense<[0.0, 0.0]> : tensor<2xf64>
  return
}

// CHECK-LABEL: func.func private @diffestore_oob
// CHECK:       stablehlo.compare GE,
// CHECK-NOT:   stablehlo.compare LE,
// CHECK:       stablehlo.reshape
// CHECK:       "stablehlo.gather"
// CHECK:       stablehlo.select
// CHECK-LABEL: func.func private @diffesub_oob
// CHECK:       stablehlo.compare GE,
// CHECK:       stablehlo.compare LE,
// CHECK:       stablehlo.and
// CHECK:       stablehlo.negate
// CHECK:       stablehlo.select
// CHECK-LABEL: func.func private @diffewindow_2d_oob
// CHECK:       stablehlo.reduce({{.*}}) applies stablehlo.and across dimensions = [0]
// CHECK:       stablehlo.broadcast_in_dim {{.*}} dims = [0]
// CHECK:       stablehlo.select
// CHECK-LABEL: func.func private @diffeui64_oob
// CHECK-NOT:   stablehlo.compare GE,
// CHECK:       stablehlo.compare LE, {{.*}}, UNSIGNED
// CHECK:       stablehlo.select
// CHECK-LABEL: func.func private @diffei8_wide_dim
// CHECK:       stablehlo.constant dense<[127, 9]> : tensor<2xi8>
// CHECK:       stablehlo.select
// CHECK-LABEL: func.func private @diffeui8_wide_dim
// CHECK-NOT:   stablehlo.compare
// CHECK:       "stablehlo.gather"
// CHECK-NOT:   stablehlo.select
// CHECK:       return
// CHECK-LABEL: func.func private @diffeinbounds_attr
// CHECK-NOT:   stablehlo.compare
// CHECK:       "stablehlo.gather"
// CHECK-NOT:   stablehlo.select
// CHECK:       return
// CHECK-LABEL: func.func private @diffezero_input
// CHECK-NOT:   stablehlo.gather
// CHECK-NOT:   stablehlo.select
// CHECK:       return
// CHECK-LABEL: func.func private @diffecomplex_batched_oob
// CHECK:       stablehlo.select {{.*}} : tensor<2x3xi1>, tensor<2x3xcomplex<f64>>
// CHECK-LABEL: func.func private @diffescalar_idx_oob
// CHECK:       stablehlo.select {{.*}} : tensor<i1>, tensor<2xf64>
