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
