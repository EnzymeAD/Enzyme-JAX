// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=select_static_mask_to_dus(1)" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// An empty mask always folds to the kept operand, even when both operands are
// block arguments.
func.func @empty_fold(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %last = stablehlo.pad %true, %false, low = [3, 0], high = [0, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %mask = stablehlo.and %first, %last : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @empty_fold(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-NOT:     stablehlo.select
// CHECK:         return %[[B]]

// -----

// A logical select with an empty mask folds to the other operand.
func.func @empty_fold_logical(%a: tensor<4x4xi1>, %b: tensor<4x4xi1>) -> tensor<4x4xi1> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %last = stablehlo.pad %true, %false, low = [3, 0], high = [0, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %empty = stablehlo.and %first, %last : tensor<4x4xi1>
  %all = stablehlo.not %empty : tensor<4x4xi1>
  %of_a = stablehlo.and %empty, %a : tensor<4x4xi1>
  %of_b = stablehlo.and %all, %b : tensor<4x4xi1>
  %result = stablehlo.or %of_a, %of_b : tensor<4x4xi1>
  return %result : tensor<4x4xi1>
}

// CHECK-LABEL: func.func @empty_fold_logical(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xi1>, %[[B:.+]]: tensor<4x4xi1>)
// CHECK-NOT:     stablehlo.or
// CHECK:         return %[[B]]

// -----

// A single multi-dimensional box with a single-use defining op rewrites so the
// written op can shrink to the box.
func.func @single_2d_single_use(%a: tensor<1x8x8xf32>, %b: tensor<1x8x8xf32>) -> tensor<1x8x8xf32> {
  %true_row = stablehlo.constant dense<true> : tensor<1x1x8xi1>
  %true_col = stablehlo.constant dense<true> : tensor<1x8x1xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %row = stablehlo.pad %true_row, %false, low = [0, 7, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1x8xi1>, tensor<i1>) -> tensor<1x8x8xi1>
  %col = stablehlo.pad %true_col, %false, low = [0, 0, 0], high = [0, 0, 7], interior = [0, 0, 0] : (tensor<1x8x1xi1>, tensor<i1>) -> tensor<1x8x8xi1>
  %mask = stablehlo.and %row, %col : tensor<1x8x8xi1>
  %written = stablehlo.sine %a : tensor<1x8x8xf32>
  %result = stablehlo.select %mask, %written, %b : tensor<1x8x8xi1>, tensor<1x8x8xf32>
  return %result : tensor<1x8x8xf32>
}

// CHECK-LABEL: func.func @single_2d_single_use(
// CHECK-SAME:      %[[A:.+]]: tensor<1x8x8xf32>, %[[B:.+]]: tensor<1x8x8xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C7:.+]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK:         %[[SIN:.+]] = stablehlo.sine %[[A]]
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[SIN]] [0:1, 7:8, 0:1]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C0]], %[[C7]], %[[C0]]
// CHECK:         return %[[DUS]]

// -----

// A single multi-dimensional box writing a shared constant still rewrites.
func.func @single_2d_constant(%b: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %mask = stablehlo.constant dense<[[true, false, false, false], [false, false, false, false], [false, false, false, false], [false, false, false, false]]> : tensor<4x4xi1>
  %zero = stablehlo.constant dense<0.0> : tensor<4x4xf32>
  %result = stablehlo.select %mask, %zero, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result, %zero : tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func.func @single_2d_constant(
// CHECK-SAME:      %[[B:.+]]: tensor<4x4xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4x4xf32>
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[ZERO]] [0:1, 0:1]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C0]], %[[C0]]
// CHECK:         return %[[DUS]], %[[ZERO]]

// -----

// A single multi-dimensional box writing a shared broadcast of a constant
// still rewrites.
func.func @single_2d_constant_broadcast(%b: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %mask = stablehlo.constant dense<[[true, false, false, false], [false, false, false, false], [false, false, false, false], [false, false, false, false]]> : tensor<4x4xi1>
  %scalar = stablehlo.constant dense<1.0> : tensor<f32>
  %one = stablehlo.broadcast_in_dim %scalar, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
  %result = stablehlo.select %mask, %one, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result, %one : tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func.func @single_2d_constant_broadcast(
// CHECK-SAME:      %[[B:.+]]: tensor<4x4xf32>)
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %{{.+}} [0:1, 0:1]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]]
// CHECK:         return %[[DUS]]

// -----

// A shared broadcast of a non-constant is not rewritten.
func.func @single_2d_nonconst_broadcast_shared(%s: tensor<f32>, %b: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %mask = stablehlo.constant dense<[[true, false, false, false], [false, false, false, false], [false, false, false, false], [false, false, false, false]]> : tensor<4x4xi1>
  %bcast = stablehlo.broadcast_in_dim %s, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
  %result = stablehlo.select %mask, %bcast, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result, %bcast : tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func.func @single_2d_nonconst_broadcast_shared(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// A bare block argument has no defining op to shrink.
func.func @single_2d_block_arg(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %mask = stablehlo.constant dense<[[true, false, false, false], [false, false, false, false], [false, false, false, false], [false, false, false, false]]> : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @single_2d_block_arg(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// A multi-use non-constant written operand cannot be shrunk away.
func.func @single_2d_multi_use(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %mask = stablehlo.constant dense<[[true, false, false, false], [false, false, false, false], [false, false, false, false], [false, false, false, false]]> : tensor<4x4xi1>
  %written = stablehlo.sine %a : tensor<4x4xf32>
  %result = stablehlo.select %mask, %written, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result, %written : tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func.func @single_2d_multi_use(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// A 1D slice is skipped in guarded mode to avoid turning the update into a
// multi-way concatenate.
func.func @single_1d_slice(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %mask = stablehlo.pad %true, %false, low = [1, 0], high = [2, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %written = stablehlo.sine %a : tensor<4x4xf32>
  %result = stablehlo.select %mask, %written, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @single_1d_slice(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Multiple boxes are skipped in guarded mode.
func.func @two_2d_boxes(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %mask = stablehlo.constant dense<[[true, false, false, false], [false, false, false, false], [false, false, false, false], [false, false, false, true]]> : tensor<4x4xi1>
  %written = stablehlo.sine %a : tensor<4x4xf32>
  %result = stablehlo.select %mask, %written, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @two_2d_boxes(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// When the mask holds everywhere except a single 2D corner, `onFalse` is the
// written operand and its single-use check applies.
func.func @single_2d_flipped(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %mask = stablehlo.constant dense<[[false, true, true, true], [true, true, true, true], [true, true, true, true], [true, true, true, true]]> : tensor<4x4xi1>
  %written = stablehlo.sine %b : tensor<4x4xf32>
  %result = stablehlo.select %mask, %a, %written : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @single_2d_flipped(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK:         %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK:         %[[SIN:.+]] = stablehlo.sine %[[B]]
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[SIN]] [0:1, 0:1]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[A]], %[[SLICE]], %[[C0]], %[[C0]]
// CHECK:         return %[[DUS]]

// -----

// A logical select on a single 2D corner rewrites when both the written value
// and its enclosing conjunction have a single use.
func.func @logical_single_2d_single_use(%a: tensor<4x4xi1>, %b: tensor<4x4xi1>) -> tensor<4x4xi1> {
  %true = stablehlo.constant dense<true> : tensor<1x1xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %mask = stablehlo.pad %true, %false, low = [3, 0], high = [0, 3], interior = [0, 0] : (tensor<1x1xi1>, tensor<i1>) -> tensor<4x4xi1>
  %rest = stablehlo.not %mask : tensor<4x4xi1>
  %written = stablehlo.not %a : tensor<4x4xi1>
  %of_a = stablehlo.and %mask, %written : tensor<4x4xi1>
  %of_b = stablehlo.and %b, %rest : tensor<4x4xi1>
  %result = stablehlo.or %of_a, %of_b : tensor<4x4xi1>
  return %result : tensor<4x4xi1>
}

// CHECK-LABEL: func.func @logical_single_2d_single_use(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xi1>, %[[B:.+]]: tensor<4x4xi1>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[NOT:.+]] = stablehlo.not %[[A]]
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[NOT]] [3:4, 0:1]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C3]], %[[C0]]
// CHECK:         return %[[DUS]]

// -----

// If the conjunction around the written value has another user, the written
// value remains live at full size, so guarded mode keeps the logical select.
func.func @logical_single_2d_shared_and(%a: tensor<4x4xi1>, %b: tensor<4x4xi1>) -> (tensor<4x4xi1>, tensor<4x4xi1>) {
  %true = stablehlo.constant dense<true> : tensor<1x1xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %mask = stablehlo.pad %true, %false, low = [3, 0], high = [0, 3], interior = [0, 0] : (tensor<1x1xi1>, tensor<i1>) -> tensor<4x4xi1>
  %rest = stablehlo.not %mask : tensor<4x4xi1>
  %written = stablehlo.not %a : tensor<4x4xi1>
  %of_a = stablehlo.and %mask, %written : tensor<4x4xi1>
  %of_b = stablehlo.and %b, %rest : tensor<4x4xi1>
  %result = stablehlo.or %of_a, %of_b : tensor<4x4xi1>
  return %result, %of_a : tensor<4x4xi1>, tensor<4x4xi1>
}

// CHECK-LABEL: func.func @logical_single_2d_shared_and(
// CHECK:         stablehlo.or
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Empty-mask folding still respects incompatible sharding in guarded mode.
func.func @empty_resharded(%a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %mask = stablehlo.constant dense<true> : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @empty_resharded(
// CHECK:         stablehlo.select
