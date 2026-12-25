// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=scatter_op_canon" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// Dynamic scalar component (provably in `[0, 8]` via `clamp`) concatenated with
// static unit-stride grid iotas rewrites directly to `dynamic_update_slice`.
func.func @dynamic_scalar_with_2d_iota(%dst: tensor<9x22x54xf64>, %k: tensor<i64>, %upd: tensor<22x54xf64>) -> tensor<9x22x54xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c8 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<22x54x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<22x54x1xi64>
  %i1 = stablehlo.iota dim = 1 : tensor<22x54x1xi64>
  %idx = stablehlo.concatenate %kb, %i0, %i1, dim = 2 : (tensor<22x54x1xi64>, tensor<22x54x1xi64>, tensor<22x54x1xi64>) -> tensor<22x54x3xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1, 2],
      scatter_dims_to_operand_dims = [0, 1, 2],
      index_vector_dim = 2
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<9x22x54xf64>, tensor<22x54x3xi64>, tensor<22x54xf64>) -> tensor<9x22x54xf64>
  return %res : tensor<9x22x54xf64>
}

// CHECK-LABEL: func.func @dynamic_scalar_with_2d_iota
// CHECK-NOT:     stablehlo.scatter
// CHECK:         %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK:         %[[KC:.+]] = stablehlo.clamp
// CHECK:         %[[R:.+]] = stablehlo.reshape %arg2 : (tensor<22x54xf64>) -> tensor<1x22x54xf64>
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %arg0, %[[R]], %[[KC]], %[[C0]], %[[C0]] : (tensor<9x22x54xf64>, tensor<1x22x54xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<9x22x54xf64>
// CHECK:         return %[[DUS]]

// -----

// Transposed & reversed static grid with sub-slice offset, dynamic scalar in
// the middle operand dim, and `complex<f32>` elements.
func.func @dynamic_scalar_transposed_reversed_complex(%dst: tensor<10x7x8xcomplex<f32>>, %k: tensor<i32>, %upd: tensor<5x4xcomplex<f32>>) -> tensor<10x7x8xcomplex<f32>> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c6 = stablehlo.constant dense<6> : tensor<i32>
  %c7 = stablehlo.constant dense<7> : tensor<5x4x1xi32>
  %c2 = stablehlo.constant dense<2> : tensor<5x4x1xi32>
  %kc = stablehlo.clamp %c0, %k, %c6 : tensor<i32>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i32>) -> tensor<5x4x1xi32>
  // operand dim 0 gets grid dim 1 shifted by +2 -> [2..5]
  %g1 = stablehlo.iota dim = 1 : tensor<5x4x1xi32>
  %d0 = stablehlo.add %g1, %c2 : tensor<5x4x1xi32>
  // operand dim 2 gets 7 - grid dim 0 -> [7, 6, 5, 4, 3] (reversed, start 3)
  %g0 = stablehlo.iota dim = 0 : tensor<5x4x1xi32>
  %d2 = stablehlo.subtract %c7, %g0 : tensor<5x4x1xi32>
  %idx = stablehlo.concatenate %d0, %kb, %d2, dim = 2 : (tensor<5x4x1xi32>, tensor<5x4x1xi32>, tensor<5x4x1xi32>) -> tensor<5x4x3xi32>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1, 2],
      scatter_dims_to_operand_dims = [0, 1, 2],
      index_vector_dim = 2
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<complex<f32>>, %b: tensor<complex<f32>>):
    stablehlo.return %b : tensor<complex<f32>>
  }) : (tensor<10x7x8xcomplex<f32>>, tensor<5x4x3xi32>, tensor<5x4xcomplex<f32>>) -> tensor<10x7x8xcomplex<f32>>
  return %res : tensor<10x7x8xcomplex<f32>>
}

// CHECK-LABEL: func.func @dynamic_scalar_transposed_reversed_complex
// CHECK-NOT:     stablehlo.scatter
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[KC:.+]] = stablehlo.clamp
// CHECK:         %[[TR:.+]] = stablehlo.transpose %arg2, dims = [1, 0] : (tensor<5x4xcomplex<f32>>) -> tensor<4x5xcomplex<f32>>
// CHECK:         %[[R:.+]] = stablehlo.reshape %[[TR]] : (tensor<4x5xcomplex<f32>>) -> tensor<4x1x5xcomplex<f32>>
// CHECK:         %[[REV:.+]] = stablehlo.reverse %[[R]], dims = [2] : tensor<4x1x5xcomplex<f32>>
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %arg0, %[[REV]], %[[C2]], %[[KC]], %[[C3]] : (tensor<10x7x8xcomplex<f32>>, tensor<4x1x5xcomplex<f32>>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<10x7x8xcomplex<f32>>
// CHECK:         return %[[DUS]]

// -----

// `enzymexla.inbounds` allows rewriting an unguarded dynamic scalar, and
// `sdy.sharding` on the scatter is preserved on the replacement DUS.
sdy.mesh @mesh = <["x"=2]>
func.func @dynamic_scalar_inbounds_sharding(%dst: tensor<9x4xf32>, %k: tensor<i64>, %upd: tensor<4xf32>) -> tensor<9x4xf32> {
  %kb = stablehlo.broadcast_in_dim %k, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %i0, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) {enzymexla.inbounds, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<9x4xf32>, tensor<4x2xi64>, tensor<4xf32>) -> tensor<9x4xf32>
  return %res : tensor<9x4xf32>
}

// CHECK-LABEL: func.func @dynamic_scalar_inbounds_sharding
// CHECK-NOT:     stablehlo.scatter
// CHECK:         stablehlo.dynamic_update_slice {{.*}}sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>

// -----

// Partial window scatter: operand dim 0 is dynamic scalar (`inserted_window_dims=[0]`),
// operand dim 1 is a static window (`update_window_dims=[1]`), operand dim 2 is
// static grid (`inserted_window_dims=[2]`).
func.func @dynamic_scalar_partial_window(%dst: tensor<6x5x4xf32>, %k: tensor<i64>, %upd: tensor<4x3xf32>) -> tensor<6x5x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c5 = stablehlo.constant dense<5> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c5 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %c1, %i0, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x3xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0, 2],
      scatter_dims_to_operand_dims = [0, 1, 2],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<6x5x4xf32>, tensor<4x3xi64>, tensor<4x3xf32>) -> tensor<6x5x4xf32>
  return %res : tensor<6x5x4xf32>
}

// CHECK-LABEL: func.func @dynamic_scalar_partial_window
// CHECK-NOT:     stablehlo.scatter
// CHECK-DAG:     %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK:         %[[TR:.+]] = stablehlo.transpose %arg2, dims = [1, 0] : (tensor<4x3xf32>) -> tensor<3x4xf32>
// CHECK:         %[[R:.+]] = stablehlo.reshape %[[TR]] : (tensor<3x4xf32>) -> tensor<1x3x4xf32>
// CHECK:         stablehlo.dynamic_update_slice %arg0, %[[R]], %{{.+}}, %[[C1]], %[[C0]] : (tensor<6x5x4xf32>, tensor<1x3x4xf32>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<6x5x4xf32>

// -----

// Negative: unbounded dynamic scalar (may be < 0 or >= 9) must NOT rewrite to
// DUS, because scatter drops out-of-bounds writes while DUS clamps them.
func.func @dynamic_scalar_unbounded_not_rewritten(%dst: tensor<9x4xf64>, %k: tensor<i64>, %upd: tensor<4xf64>) -> tensor<9x4xf64> {
  %kb = stablehlo.broadcast_in_dim %k, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %i0, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<9x4xf64>, tensor<4x2xi64>, tensor<4xf64>) -> tensor<9x4xf64>
  return %res : tensor<9x4xf64>
}

// CHECK-LABEL: func.func @dynamic_scalar_unbounded_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: dynamic scalar bounded to `[0, 9]` exceeds `dimSize - 1 = 8` and
// must NOT rewrite to DUS.
func.func @dynamic_scalar_oob_hi_not_rewritten(%dst: tensor<9x4xf64>, %k: tensor<i64>, %upd: tensor<4xf64>) -> tensor<9x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c9 = stablehlo.constant dense<9> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c9 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %i0, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<9x4xf64>, tensor<4x2xi64>, tensor<4xf64>) -> tensor<9x4xf64>
  return %res : tensor<9x4xf64>
}

// CHECK-LABEL: func.func @dynamic_scalar_oob_hi_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: non-setindex (add-accumulation) scatter must NOT rewrite to DUS.
func.func @dynamic_scalar_add_not_rewritten(%dst: tensor<9x4xf64>, %k: tensor<i64>, %upd: tensor<4xf64>) -> tensor<9x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c8 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %i0, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %sum = stablehlo.add %a, %b : tensor<f64>
    stablehlo.return %sum : tensor<f64>
  }) : (tensor<9x4xf64>, tensor<4x2xi64>, tensor<4xf64>) -> tensor<9x4xf64>
  return %res : tensor<9x4xf64>
}

// CHECK-LABEL: func.func @dynamic_scalar_add_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: non-unit stride (`2 * iota`) cannot be represented as a single DUS.
func.func @dynamic_scalar_strided_not_rewritten(%dst: tensor<9x8xf64>, %k: tensor<i64>, %upd: tensor<4xf64>) -> tensor<9x8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<4x1xi64>
  %kc = stablehlo.clamp %c0, %k, %c8 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %s0 = stablehlo.multiply %i0, %c2 : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %s0, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<9x8xf64>, tensor<4x2xi64>, tensor<4xf64>) -> tensor<9x8xf64>
  return %res : tensor<9x8xf64>
}

// CHECK-LABEL: func.func @dynamic_scalar_strided_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: duplicate scatter writes (grid dim 0 of size 4 is not indexed by
// any ramp) must NOT rewrite to DUS.
func.func @dynamic_scalar_duplicate_grid_not_rewritten(%dst: tensor<9x4xf64>, %k: tensor<i64>, %upd: tensor<4xf64>) -> tensor<9x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c8 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %c1, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = false
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<9x4xf64>, tensor<4x2xi64>, tensor<4xf64>) -> tensor<9x4xf64>
  return %res : tensor<9x4xf64>
}

// CHECK-LABEL: func.func @dynamic_scalar_duplicate_grid_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// ConstantSetindex scatter rewrites directly to a splat constant of the DUS
// update shape without emitting transpose/reshape/reverse of the splat.
func.func @dynamic_scalar_constant_setindex(%dst: tensor<9x4x5xf32>, %k: tensor<i64>, %upd: tensor<5x4xf32>) -> tensor<9x4x5xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c8 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<5x4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<5x4x1xi64>
  %i1 = stablehlo.iota dim = 1 : tensor<5x4x1xi64>
  %idx = stablehlo.concatenate %kb, %i1, %i0, dim = 2 : (tensor<5x4x1xi64>, tensor<5x4x1xi64>, tensor<5x4x1xi64>) -> tensor<5x4x3xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1, 2],
      scatter_dims_to_operand_dims = [0, 1, 2],
      index_vector_dim = 2
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %cst = stablehlo.constant dense<3.5> : tensor<f32>
    stablehlo.return %cst : tensor<f32>
  }) : (tensor<9x4x5xf32>, tensor<5x4x3xi64>, tensor<5x4xf32>) -> tensor<9x4x5xf32>
  return %res : tensor<9x4x5xf32>
}

// CHECK-LABEL: func.func @dynamic_scalar_constant_setindex
// CHECK-NOT:     stablehlo.scatter
// CHECK-NOT:     stablehlo.transpose
// CHECK-NOT:     stablehlo.reshape
// CHECK:         %[[SPLAT:.+]] = stablehlo.constant dense<3.500000e+00> : tensor<1x4x5xf32>
// CHECK:         stablehlo.dynamic_update_slice %arg0, %[[SPLAT]]

// -----

// Unsorted `scatter_dims_to_operand_dims = [2, 1, 0]` with two reversed dims
// emits canonical sorted `reverse dims = [0, 2]`.
func.func @unsorted_reversed_dims(%dst: tensor<5x7x4xf32>, %k: tensor<i32>, %upd: tensor<4x5xf32>) -> tensor<5x7x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c6 = stablehlo.constant dense<6> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<4x5x1xi32>
  %c4 = stablehlo.constant dense<4> : tensor<4x5x1xi32>
  %kc = stablehlo.clamp %c0, %k, %c6 : tensor<i32>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i32>) -> tensor<4x5x1xi32>
  %g0 = stablehlo.iota dim = 0 : tensor<4x5x1xi32>
  %g1 = stablehlo.iota dim = 1 : tensor<4x5x1xi32>
  %r2 = stablehlo.subtract %c3, %g0 : tensor<4x5x1xi32>
  %r0 = stablehlo.subtract %c4, %g1 : tensor<4x5x1xi32>
  %idx = stablehlo.concatenate %r2, %kb, %r0, dim = 2 : (tensor<4x5x1xi32>, tensor<4x5x1xi32>, tensor<4x5x1xi32>) -> tensor<4x5x3xi32>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1, 2],
      scatter_dims_to_operand_dims = [2, 1, 0],
      index_vector_dim = 2
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<5x7x4xf32>, tensor<4x5x3xi32>, tensor<4x5xf32>) -> tensor<5x7x4xf32>
  return %res : tensor<5x7x4xf32>
}

// CHECK-LABEL: func.func @unsorted_reversed_dims
// CHECK-NOT:     stablehlo.scatter
// CHECK:         stablehlo.reverse %{{.+}}, dims = [0, 2]
// CHECK:         stablehlo.dynamic_update_slice

// -----

// Moving only a unit grid dimension (`tensor<1x3x4xf32>` -> `tensor<3x4xf32>`)
// skips emitting a redundant `transpose`.
func.func @unit_grid_dim_skips_transpose(%dst: tensor<8x4xf32>, %k: tensor<i32>, %upd: tensor<1x3x4xf32>) -> tensor<8x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c5 = stablehlo.constant dense<5> : tensor<i32>
  %kc = stablehlo.clamp %c0, %k, %c5 : tensor<i32>
  %idx = stablehlo.reshape %kc : (tensor<i32>) -> tensor<1x1xi32>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1, 2],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8x4xf32>, tensor<1x1xi32>, tensor<1x3x4xf32>) -> tensor<8x4xf32>
  return %res : tensor<8x4xf32>
}

// CHECK-LABEL: func.func @unit_grid_dim_skips_transpose
// CHECK-NOT:     stablehlo.scatter
// CHECK-NOT:     stablehlo.transpose
// CHECK:         %[[R:.+]] = stablehlo.reshape %arg2 : (tensor<1x3x4xf32>) -> tensor<3x4xf32>
// CHECK:         stablehlo.dynamic_update_slice %arg0, %[[R]]

// -----

// Uniform dynamic scalar extracted through `pad` and `slice`.
func.func @dynamic_scalar_via_pad_and_slice(%dst: tensor<9x4xf32>, %k: tensor<i64>, %upd: tensor<4xf32>) -> tensor<9x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c8 : tensor<i64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %padded = stablehlo.pad %i0, %kc, low = [0, 1], high = [0, 1], interior = [0, 0] : (tensor<4x1xi64>, tensor<i64>) -> tensor<4x3xi64>
  %idx = stablehlo.slice %padded [0:4, 0:2] : (tensor<4x3xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<9x4xf32>, tensor<4x2xi64>, tensor<4xf32>) -> tensor<9x4xf32>
  return %res : tensor<9x4xf32>
}

// CHECK-LABEL: func.func @dynamic_scalar_via_pad_and_slice
// CHECK-NOT:     stablehlo.scatter
// CHECK:         stablehlo.dynamic_update_slice

// -----

// Negative: `INT64_MAX + iota` wraps in `i64` (producing negative indices) and
// must NOT overflow or rewrite to DUS.
func.func @int64_max_plus_iota_not_rewritten(%dst: tensor<4x4xf32>, %k: tensor<i64>, %upd: tensor<4xf32>) -> tensor<4x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c3 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %cmax = stablehlo.constant dense<9223372036854775807> : tensor<4x1xi64>
  %wrap = stablehlo.add %i0, %cmax : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %wrap, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x4xf32>, tensor<4x2xi64>, tensor<4xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @int64_max_plus_iota_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: `i8` constant addition `100 + 50` wraps to `-106` (out of bounds),
// NOT `150`, and must NOT rewrite to DUS.
func.func @i8_const_add_wrap_not_rewritten(%dst: tensor<4x200xf32>, %k: tensor<i8>, %upd: tensor<4xf32>) -> tensor<4x200xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i8>
  %c3 = stablehlo.constant dense<3> : tensor<i8>
  %kc = stablehlo.clamp %c0, %k, %c3 : tensor<i8>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i8>) -> tensor<4x1xi8>
  %c100 = stablehlo.constant dense<100> : tensor<4x1xi8>
  %c50 = stablehlo.constant dense<50> : tensor<4x1xi8>
  %wrap = stablehlo.add %c100, %c50 : tensor<4x1xi8>
  %idx = stablehlo.concatenate %kb, %wrap, dim = 1 : (tensor<4x1xi8>, tensor<4x1xi8>) -> tensor<4x2xi8>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = false
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x200xf32>, tensor<4x2xi8>, tensor<4xf32>) -> tensor<4x200xf32>
  return %res : tensor<4x200xf32>
}

// CHECK-LABEL: func.func @i8_const_add_wrap_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: `convert(add(iota_i8, 126) -> i64)` wraps at `126 + 2 = -128` in
// `i8` before widening to `i64` and must NOT rewrite to DUS.
func.func @convert_after_i8_wrap_not_rewritten(%dst: tensor<4x200xf32>, %k: tensor<i64>, %upd: tensor<4xf32>) -> tensor<4x200xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c3 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi8>
  %c126 = stablehlo.constant dense<126> : tensor<4x1xi8>
  %wrap8 = stablehlo.add %i0, %c126 : tensor<4x1xi8>
  %wide = stablehlo.convert %wrap8 : (tensor<4x1xi8>) -> tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %wide, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x200xf32>, tensor<4x2xi64>, tensor<4xf32>) -> tensor<4x200xf32>
  return %res : tensor<4x200xf32>
}

// CHECK-LABEL: func.func @convert_after_i8_wrap_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: non-`HLO_Int` index types (`si32`, `i1`) are legal on `scatter`
// but illegal on `dynamic_update_slice` and must NOT rewrite.
func.func @non_hlo_int_indices_not_rewritten(%dst: tensor<4x4xf32>, %idx_si: tensor<1x2xsi32>, %b: tensor<i1>, %upd_si: tensor<1xf32>, %upd1: tensor<2xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %r1 = "stablehlo.scatter"(%dst, %idx_si, %upd_si) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %u: tensor<f32>):
    stablehlo.return %u : tensor<f32>
  }) {enzymexla.inbounds} : (tensor<4x4xf32>, tensor<1x2xsi32>, tensor<1xf32>) -> tensor<4x4xf32>

  %bb = stablehlo.broadcast_in_dim %b, dims = [] : (tensor<i1>) -> tensor<2x1xi1>
  %b0 = stablehlo.constant dense<[[0], [1]]> : tensor<2x1xi1>
  %idx1 = stablehlo.concatenate %bb, %b0, dim = 1 : (tensor<2x1xi1>, tensor<2x1xi1>) -> tensor<2x2xi1>
  %r2 = "stablehlo.scatter"(%dst, %idx1, %upd1) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %u: tensor<f32>):
    stablehlo.return %u : tensor<f32>
  }) {enzymexla.inbounds} : (tensor<4x4xf32>, tensor<2x2xi1>, tensor<2xf32>) -> tensor<4x4xf32>
  return %r1, %r2 : tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func.func @non_hlo_int_indices_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: mixed promotable element types (`f32` operand, `f16` updates) are
// legal on `scatter` but illegal on `dynamic_update_slice` and must NOT rewrite.
func.func @mixed_element_types_not_rewritten(%dst: tensor<4x4xf32>, %k: tensor<i64>, %upd: tensor<4xf16>) -> tensor<4x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %kc = stablehlo.clamp %c0, %k, %c3 : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %kc, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
  %i0 = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %idx = stablehlo.concatenate %kb, %i0, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %res = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1
    >,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x4xf32>, tensor<4x2xi64>, tensor<4xf16>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @mixed_element_types_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice
