// RUN: enzymexlamlir-opt %s --auto-batching --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=triangular_solve_slice_to_batch;concat_insert_dim_triangular_solve" --transform-interpreter --enzyme-hlo-remove-transform --canonicalize | FileCheck %s --check-prefix=TD

module {
  // Both operands sliced inside a constant-trip while loop.
  func.func @while_ts(%A: tensor<4x2x2xf64>, %b: tensor<4x2x1xf64>) -> tensor<4x2x1xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %init = stablehlo.constant dense<0.0> : tensor<4x2x1xf64>
    %r:2 = stablehlo.while(%i = %c0, %acc = %init) : tensor<i64>, tensor<4x2x1xf64>
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %As = stablehlo.dynamic_slice %A, %i, %c0, %c0, sizes = [1, 2, 2] : (tensor<4x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x2xf64>
      %Ar = stablehlo.reshape %As : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
      %bs = stablehlo.dynamic_slice %b, %i, %c0, %c0, sizes = [1, 2, 1] : (tensor<4x2x1xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x1xf64>
      %br = stablehlo.reshape %bs : (tensor<1x2x1xf64>) -> tensor<2x1xf64>
      %x = "stablehlo.triangular_solve"(%Ar, %br) <{left_side = true, lower = false, transpose_a = #stablehlo<transpose TRANSPOSE>, unit_diagonal = true}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
      %xr = stablehlo.reshape %x : (tensor<2x1xf64>) -> tensor<1x2x1xf64>
      %acc1 = stablehlo.dynamic_update_slice %acc, %xr, %i, %c0, %c0 : (tensor<4x2x1xf64>, tensor<1x2x1xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x1xf64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<4x2x1xf64>
    }
    return %r#1 : tensor<4x2x1xf64>
  }

  // Loop-invariant `A` with sliced `b` (broadcasts `A` to match batch dim).
  func.func @while_ts_invariant_a(%A: tensor<2x2xf64>, %b: tensor<4x2x1xf64>) -> tensor<4x2x1xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %init = stablehlo.constant dense<0.0> : tensor<4x2x1xf64>
    %r:2 = stablehlo.while(%i = %c0, %acc = %init) : tensor<i64>, tensor<4x2x1xf64>
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %bs = stablehlo.dynamic_slice %b, %i, %c0, %c0, sizes = [1, 2, 1] : (tensor<4x2x1xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x1xf64>
      %br = stablehlo.reshape %bs : (tensor<1x2x1xf64>) -> tensor<2x1xf64>
      %x = "stablehlo.triangular_solve"(%A, %br) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
      %xr = stablehlo.reshape %x : (tensor<2x1xf64>) -> tensor<1x2x1xf64>
      %acc1 = stablehlo.dynamic_update_slice %acc, %xr, %i, %c0, %c0 : (tensor<4x2x1xf64>, tensor<1x2x1xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x1xf64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<4x2x1xf64>
    }
    return %r#1 : tensor<4x2x1xf64>
  }

  // Parallel while loop (`ParallelWhileToBatchedScatter`) with invariant `A`.
  func.func @parallel_while_ts(%A: tensor<2x2xf64>, %b: tensor<4x2x1xf64>, %init: tensor<4x2x1xf64>) -> tensor<4x2x1xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %acc = %init) : tensor<i64>, tensor<4x2x1xf64> attributes {enzymexla.parallel}
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %bs = stablehlo.dynamic_slice %b, %i, %c0, %c0, sizes = [1, 2, 1] : (tensor<4x2x1xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x1xf64>
      %br = stablehlo.reshape %bs : (tensor<1x2x1xf64>) -> tensor<2x1xf64>
      %x = "stablehlo.triangular_solve"(%A, %br) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
      %xr = stablehlo.reshape %x : (tensor<2x1xf64>) -> tensor<1x2x1xf64>
      %acc1 = stablehlo.dynamic_update_slice %acc, %xr, %i, %c0, %c0 : (tensor<4x2x1xf64>, tensor<1x2x1xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x1xf64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<4x2x1xf64>
    }
    return %r#1 : tensor<4x2x1xf64>
  }

  // `SliceToBatch`.
  func.func @slice_to_batch_ts(%A: tensor<2x2x2xf64>, %b0: tensor<2x1xf64>, %b1: tensor<2x1xf64>) -> (tensor<2x1xf64>, tensor<2x1xf64>) {
    %s0 = stablehlo.slice %A [0:1, 0:2, 0:2] : (tensor<2x2x2xf64>) -> tensor<1x2x2xf64>
    %s1 = stablehlo.slice %A [1:2, 0:2, 0:2] : (tensor<2x2x2xf64>) -> tensor<1x2x2xf64>
    %r0 = stablehlo.reshape %s0 : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
    %r1 = stablehlo.reshape %s1 : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
    %x0 = "stablehlo.triangular_solve"(%r0, %b0) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    %x1 = "stablehlo.triangular_solve"(%r1, %b1) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    return %x0, %x1 : tensor<2x1xf64>, tensor<2x1xf64>
  }

  // `ConcatInsertDimToBatch`.
  func.func @concat_ts(%a0: tensor<2x2xf64>, %b0: tensor<2x1xf64>, %a1: tensor<2x2xf64>, %b1: tensor<2x1xf64>) -> tensor<2x2x1xf64> {
    %x0 = "stablehlo.triangular_solve"(%a0, %b0) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    %x1 = "stablehlo.triangular_solve"(%a1, %b1) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    %r0 = stablehlo.reshape %x0 : (tensor<2x1xf64>) -> tensor<1x2x1xf64>
    %r1 = stablehlo.reshape %x1 : (tensor<2x1xf64>) -> tensor<1x2x1xf64>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1x2x1xf64>, tensor<1x2x1xf64>) -> tensor<2x2x1xf64>
    return %c : tensor<2x2x1xf64>
  }

  // Negative test: mismatched `lower` attribute must not be batched together.
  func.func @concat_ts_mismatch(%a0: tensor<2x2xf64>, %b0: tensor<2x1xf64>, %a1: tensor<2x2xf64>, %b1: tensor<2x1xf64>) -> tensor<2x2x1xf64> {
    %x0 = "stablehlo.triangular_solve"(%a0, %b0) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    %x1 = "stablehlo.triangular_solve"(%a1, %b1) <{left_side = true, lower = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    %r0 = stablehlo.reshape %x0 : (tensor<2x1xf64>) -> tensor<1x2x1xf64>
    %r1 = stablehlo.reshape %x1 : (tensor<2x1xf64>) -> tensor<1x2x1xf64>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1x2x1xf64>, tensor<1x2x1xf64>) -> tensor<2x2x1xf64>
    return %c : tensor<2x2x1xf64>
  }
}

// CHECK-LABEL: func.func @while_ts(%arg0: tensor<4x2x2xf64>, %arg1: tensor<4x2x1xf64>) -> tensor<4x2x1xf64>
// CHECK-NOT:     stablehlo.while
// CHECK:         "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = true, lower = false, transpose_a = #stablehlo<transpose TRANSPOSE>, unit_diagonal = true}> : (tensor<4x2x2xf64>, tensor<4x2x1xf64>) -> tensor<4x2x1xf64>
// CHECK-NOT:     stablehlo.while

// CHECK-LABEL: func.func @while_ts_invariant_a(%arg0: tensor<2x2xf64>, %arg1: tensor<4x2x1xf64>) -> tensor<4x2x1xf64>
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[BC:.*]] = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    "stablehlo.triangular_solve"(%[[BC]], %arg1) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<4x2x2xf64>, tensor<4x2x1xf64>) -> tensor<4x2x1xf64>
// CHECK-NOT:     stablehlo.while

// CHECK-LABEL: func.func @parallel_while_ts(%arg0: tensor<2x2xf64>, %arg1: tensor<4x2x1xf64>, %arg2: tensor<4x2x1xf64>) -> tensor<4x2x1xf64>
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[BC:.*]] = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NEXT:    "stablehlo.triangular_solve"(%[[BC]], %{{.*}}) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<4x2x2xf64>, tensor<4x2x1xf64>) -> tensor<4x2x1xf64>
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.while

// TD-LABEL: func.func @slice_to_batch_ts(%arg0: tensor<2x2x2xf64>, %arg1: tensor<2x1xf64>, %arg2: tensor<2x1xf64>)
// TD:         %[[BCAT:.*]] = stablehlo.concatenate {{.*}} dim = 0 : (tensor<1x2x1xf64>, tensor<1x2x1xf64>) -> tensor<2x2x1xf64>
// TD-NEXT:    "stablehlo.triangular_solve"(%arg0, %[[BCAT]]) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2x2xf64>, tensor<2x2x1xf64>) -> tensor<2x2x1xf64>
// TD-NOT:     stablehlo.triangular_solve

// TD-LABEL: func.func @concat_ts(
// TD:         "stablehlo.triangular_solve"({{.*}}, {{.*}}) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = false}> : (tensor<2x2x2xf64>, tensor<2x2x1xf64>) -> tensor<2x2x1xf64>
// TD-NOT:     stablehlo.triangular_solve

// TD-LABEL: func.func @concat_ts_mismatch(
// TD:         "stablehlo.triangular_solve"(%arg0, %arg1) <{left_side = true, lower = true,
// TD:         "stablehlo.triangular_solve"(%arg2, %arg3) <{left_side = true, lower = false,
