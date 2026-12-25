// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=scatter_op_canon;rem_simplify" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// Counting `stablehlo.while` IV (`0 <= i < 11`) combined with `select(i >= 2,
// 11 - i, 9) - 1` is provably in `[0, 8]`, making the rank-1 size-1 scatter
// provably in-bounds for `tensor<9xf64>` and legal to rewrite to DUS.
func.func @while_iv_select_inbounds_scatter(%init: tensor<9xf64>, %v: tensor<f64>) -> tensor<9xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %c9 = stablehlo.constant dense<9> : tensor<i64>
  %c11 = stablehlo.constant dense<11> : tensor<i64>
  %cm1 = stablehlo.constant dense<-1> : tensor<i64>
  %res:2 = stablehlo.while(%i = %c0, %arr = %init) : tensor<i64>, tensor<9xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c11 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    // Even when an unrefined `enzymexla.bounds` attribute is already attached
    // to `11 - i`, descending under the `i >= 2` constraint refines it to `[1, 9]`.
    %sub = stablehlo.subtract %c11, %i {enzymexla.bounds = [[1, 11]]} : tensor<i64>
    %ge2 = stablehlo.compare GE, %i, %c2 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    %kf = stablehlo.select %ge2, %sub, %c9 : tensor<i1>, tensor<i64>
    %idx = stablehlo.add %kf, %cm1 : tensor<i64>
    %idx1 = stablehlo.reshape %idx : (tensor<i64>) -> tensor<1xi64>
    %upd = "stablehlo.scatter"(%arr, %idx1, %v) <{
      indices_are_sorted = false,
      scatter_dimension_numbers = #stablehlo.scatter<
        inserted_window_dims = [0],
        scatter_dims_to_operand_dims = [0],
        index_vector_dim = 0
      >,
      unique_indices = true
    }> ({
    ^bb0(%a: tensor<f64>, %b: tensor<f64>):
      stablehlo.return %b : tensor<f64>
    }) : (tensor<9xf64>, tensor<1xi64>, tensor<f64>) -> tensor<9xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %upd : tensor<i64>, tensor<9xf64>
  }
  return %res#1 : tensor<9xf64>
}

// CHECK-LABEL: func.func @while_iv_select_inbounds_scatter
// CHECK-NOT:     stablehlo.scatter
// CHECK:         stablehlo.dynamic_update_slice

// -----

// Piecewise linear index `select(x <= 1, x + 1, 6 - x)` over `x in [0, 5]`
// refines both arms (`[1, 2]` and `[1, 4]`) to `[1, 4]`, so `rem(_, 5)` folds.
func.func @select_piecewise_refines_both_arms() -> tensor<6xi64> {
  %x = stablehlo.iota dim = 0 : tensor<6xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6xi64>
  %c5 = stablehlo.constant dense<5> : tensor<6xi64>
  %c6 = stablehlo.constant dense<6> : tensor<6xi64>
  %le = stablehlo.compare LE, %x, %c1 : (tensor<6xi64>, tensor<6xi64>) -> tensor<6xi1>
  %t = stablehlo.add %x, %c1 : tensor<6xi64>
  %f = stablehlo.subtract %c6, %x : tensor<6xi64>
  %sel = stablehlo.select %le, %t, %f : tensor<6xi1>, tensor<6xi64>
  %r = stablehlo.remainder %sel, %c5 : tensor<6xi64>
  return %r : tensor<6xi64>
}

// CHECK-LABEL: func.func @select_piecewise_refines_both_arms
// CHECK:         %[[SEL:.+]] = stablehlo.select
// CHECK-NOT:     stablehlo.remainder
// CHECK:         return %[[SEL]]

// -----

// `select(x == 4, 0, x)` over `x in [0, 4]` excludes the upper endpoint `4` on
// the false arm (`[0, 3]`), so `rem(_, 4)` simplifies away.
func.func @select_eq_excludes_endpoint() -> tensor<5xi64> {
  %x = stablehlo.iota dim = 0 : tensor<5xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5xi64>
  %c4 = stablehlo.constant dense<4> : tensor<5xi64>
  %eq = stablehlo.compare EQ, %x, %c4 : (tensor<5xi64>, tensor<5xi64>) -> tensor<5xi1>
  %sel = stablehlo.select %eq, %c0, %x : tensor<5xi1>, tensor<5xi64>
  %r = stablehlo.remainder %sel, %c4 : tensor<5xi64>
  return %r : tensor<5xi64>
}

// CHECK-LABEL: func.func @select_eq_excludes_endpoint
// CHECK:         %[[SEL:.+]] = stablehlo.select
// CHECK-NOT:     stablehlo.remainder
// CHECK:         return %[[SEL]]

// -----

// Decreasing `stablehlo.while` IV (`10 >= i > 1`, so `i in [2, 10]`):
// `rem(i, 11)` simplifies to `i`.
func.func @while_iv_decreasing() -> tensor<i64> {
  %c10 = stablehlo.constant dense<10> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c11 = stablehlo.constant dense<11> : tensor<i64>
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %res:2 = stablehlo.while(%i = %c10, %acc = %c0) : tensor<i64>, tensor<i64>
  cond {
    %cond = stablehlo.compare GT, %i, %c1 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %r = stablehlo.remainder %i, %c11 : tensor<i64>
    %next_acc = stablehlo.add %acc, %r : tensor<i64>
    %next_i = stablehlo.subtract %i, %c1 : tensor<i64>
    stablehlo.return %next_i, %next_acc : tensor<i64>, tensor<i64>
  }
  return %res#1 : tensor<i64>
}

// CHECK-LABEL: func.func @while_iv_decreasing
// CHECK-NOT:     stablehlo.remainder
// CHECK:         stablehlo.add %iterArg_{{[0-9]+}}, %iterArg : tensor<i64>

// -----

// Negative: non-scalar constraint `x <= 1` MUST NOT propagate through
// lane-rearranging ops like `reverse(x)` (`reverse(x)[0] == 5 >= 4`).
func.func @select_reverse_vector_not_refined() -> tensor<6xi64> {
  %x = stablehlo.iota dim = 0 : tensor<6xi64>
  %c0 = stablehlo.constant dense<0> : tensor<6xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6xi64>
  %c4 = stablehlo.constant dense<4> : tensor<6xi64>
  %le = stablehlo.compare LE, %x, %c1 : (tensor<6xi64>, tensor<6xi64>) -> tensor<6xi1>
  %rev = stablehlo.reverse %x, dims = [0] : tensor<6xi64>
  %sel = stablehlo.select %le, %rev, %c0 : tensor<6xi1>, tensor<6xi64>
  %r = stablehlo.remainder %sel, %c4 : tensor<6xi64>
  return %r : tensor<6xi64>
}

// CHECK-LABEL: func.func @select_reverse_vector_not_refined
// CHECK:         stablehlo.remainder

// -----

// Negative: `i8` loop `i <= 127` with step `+1` wraps around to `-128` and
// must NOT claim `i >= 0`.
func.func @while_iv_wrapping_i8_not_refined() -> tensor<i8> {
  %c0 = stablehlo.constant dense<0> : tensor<i8>
  %c1 = stablehlo.constant dense<1> : tensor<i8>
  %c127 = stablehlo.constant dense<127> : tensor<i8>
  %res:2 = stablehlo.while(%i = %c0, %acc = %c0) : tensor<i8>, tensor<i8>
  cond {
    %cond = stablehlo.compare LE, %i, %c127 : (tensor<i8>, tensor<i8>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %r = stablehlo.remainder %i, %c127 : tensor<i8>
    %next_acc = stablehlo.add %acc, %r : tensor<i8>
    %next_i = stablehlo.add %i, %c1 : tensor<i8>
    stablehlo.return %next_i, %next_acc : tensor<i8>, tensor<i8>
  }
  return %res#1 : tensor<i8>
}

// CHECK-LABEL: func.func @while_iv_wrapping_i8_not_refined
// CHECK:         stablehlo.remainder

// -----

// Negative: `select(i >= 1, 11 - i, 9) - 1` reaches `9` at `i = 1`, which is
// out-of-bounds for `tensor<9xf64>` and must NOT rewrite to DUS.
func.func @while_iv_select_oob_scatter_not_rewritten(%init: tensor<9xf64>, %v: tensor<f64>) -> tensor<9xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c9 = stablehlo.constant dense<9> : tensor<i64>
  %c11 = stablehlo.constant dense<11> : tensor<i64>
  %cm1 = stablehlo.constant dense<-1> : tensor<i64>
  %res:2 = stablehlo.while(%i = %c0, %arr = %init) : tensor<i64>, tensor<9xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c11 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %sub = stablehlo.subtract %c11, %i : tensor<i64>
    %ge1 = stablehlo.compare GE, %i, %c1 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    %kf = stablehlo.select %ge1, %sub, %c9 : tensor<i1>, tensor<i64>
    %idx = stablehlo.add %kf, %cm1 : tensor<i64>
    %idx1 = stablehlo.reshape %idx : (tensor<i64>) -> tensor<1xi64>
    %upd = "stablehlo.scatter"(%arr, %idx1, %v) <{
      indices_are_sorted = false,
      scatter_dimension_numbers = #stablehlo.scatter<
        inserted_window_dims = [0],
        scatter_dims_to_operand_dims = [0],
        index_vector_dim = 0
      >,
      unique_indices = true
    }> ({
    ^bb0(%a: tensor<f64>, %b: tensor<f64>):
      stablehlo.return %b : tensor<f64>
    }) : (tensor<9xf64>, tensor<1xi64>, tensor<f64>) -> tensor<9xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %upd : tensor<i64>, tensor<9xf64>
  }
  return %res#1 : tensor<9xf64>
}

// CHECK-LABEL: func.func @while_iv_select_oob_scatter_not_rewritten
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Negative: the `cond` region block argument reaches `11` on the exit test
// (`rem(11, 11) == 0 != 11`) and must NOT be refined to `[0, 10]`.
func.func @while_cond_arg_not_refined() -> tensor<i64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c11 = stablehlo.constant dense<11> : tensor<i64>
  %res = stablehlo.while(%i = %c0) : tensor<i64>
  cond {
    %r = stablehlo.remainder %i, %c11 : tensor<i64>
    %cond = stablehlo.compare LT, %r, %c11 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next : tensor<i64>
  }
  return %res : tensor<i64>
}

// CHECK-LABEL: func.func @while_cond_arg_not_refined
// CHECK:         stablehlo.remainder

// -----

// Nested vector `select` inside `reverse` (under an outer vector `select`):
// bumping `laneEpoch` blocks the outer constraint across `reverse` while
// keeping the inner vector select constraint active, so `rem(_, 4)` folds.
func.func @nested_vector_select_inside_reverse(%y: tensor<6xi64>) -> tensor<6xi64> {
  %x = stablehlo.iota dim = 0 : tensor<6xi64>
  %c0 = stablehlo.constant dense<0> : tensor<6xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6xi64>
  %c4 = stablehlo.constant dense<4> : tensor<6xi64>
  %ge0 = stablehlo.compare GE, %y, %c0 : (tensor<6xi64>, tensor<6xi64>) -> tensor<6xi1>
  %nn = stablehlo.select %ge0, %y, %c0 : tensor<6xi1>, tensor<6xi64>
  %lt4 = stablehlo.compare LT, %nn, %c4 : (tensor<6xi64>, tensor<6xi64>) -> tensor<6xi1>
  %inner = stablehlo.select %lt4, %nn, %c0 : tensor<6xi1>, tensor<6xi64>
  %rev = stablehlo.reverse %inner, dims = [0] : tensor<6xi64>
  %le1 = stablehlo.compare LE, %x, %c1 : (tensor<6xi64>, tensor<6xi64>) -> tensor<6xi1>
  %outer = stablehlo.select %le1, %rev, %c0 : tensor<6xi1>, tensor<6xi64>
  %r = stablehlo.remainder %outer, %c4 : tensor<6xi64>
  return %r : tensor<6xi64>
}

// CHECK-LABEL: func.func @nested_vector_select_inside_reverse
// CHECK-NOT:     stablehlo.remainder

// -----

// Unsigned `ui8` counting loops (both ascending and descending): `rem` folds
// when step cannot wrap around.
func.func @while_iv_unsigned_ui8() -> (tensor<ui8>, tensor<ui8>) {
  %c0 = stablehlo.constant dense<0> : tensor<ui8>
  %c1 = stablehlo.constant dense<1> : tensor<ui8>
  %c10 = stablehlo.constant dense<10> : tensor<ui8>
  %c11 = stablehlo.constant dense<11> : tensor<ui8>
  %asc:2 = stablehlo.while(%i = %c0, %acc = %c0) : tensor<ui8>, tensor<ui8>
  cond {
    %cond = stablehlo.compare LT, %i, %c10 : (tensor<ui8>, tensor<ui8>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %r = stablehlo.remainder %i, %c10 : tensor<ui8>
    %nacc = stablehlo.add %acc, %r : tensor<ui8>
    %ni = stablehlo.add %i, %c1 : tensor<ui8>
    stablehlo.return %ni, %nacc : tensor<ui8>, tensor<ui8>
  }
  %dec:2 = stablehlo.while(%i = %c10, %acc = %c0) : tensor<ui8>, tensor<ui8>
  cond {
    %cond = stablehlo.compare GT, %i, %c1 : (tensor<ui8>, tensor<ui8>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %r = stablehlo.remainder %i, %c11 : tensor<ui8>
    %nacc = stablehlo.add %acc, %r : tensor<ui8>
    %ni = stablehlo.subtract %i, %c1 : tensor<ui8>
    stablehlo.return %ni, %nacc : tensor<ui8>, tensor<ui8>
  }
  return %asc#1, %dec#1 : tensor<ui8>, tensor<ui8>
}

// CHECK-LABEL: func.func @while_iv_unsigned_ui8
// CHECK-NOT:     stablehlo.remainder

// -----

// Negative: unsigned `ui8` descending loop `i >= 0` with `sub 1` underflows
// `0 - 1 = 255` and must NOT refine `i` to `[0, 10]`.
func.func @while_iv_unsigned_underflow_not_refined() -> tensor<ui8> {
  %c0 = stablehlo.constant dense<0> : tensor<ui8>
  %c1 = stablehlo.constant dense<1> : tensor<ui8>
  %c10 = stablehlo.constant dense<10> : tensor<ui8>
  %c11 = stablehlo.constant dense<11> : tensor<ui8>
  %res:2 = stablehlo.while(%i = %c10, %acc = %c0) : tensor<ui8>, tensor<ui8>
  cond {
    %cond = stablehlo.compare GE, %i, %c0 : (tensor<ui8>, tensor<ui8>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %r = stablehlo.remainder %i, %c11 : tensor<ui8>
    %nacc = stablehlo.add %acc, %r : tensor<ui8>
    %ni = stablehlo.subtract %i, %c1 : tensor<ui8>
    stablehlo.return %ni, %nacc : tensor<ui8>, tensor<ui8>
  }
  return %res#1 : tensor<ui8>
}

// CHECK-LABEL: func.func @while_iv_unsigned_underflow_not_refined
// CHECK:         stablehlo.remainder

// -----

// Negative: signed `i8` value compared with `UNSIGNED` comparison type must
// NOT refine signed range (`-1` has unsigned value `255`, not `< 4`).
func.func @select_signedness_mismatch_not_refined(%x: tensor<4xi8>) -> tensor<4xi8> {
  %c0 = stablehlo.constant dense<0> : tensor<4xi8>
  %c4 = stablehlo.constant dense<4> : tensor<4xi8>
  %lt = stablehlo.compare LT, %x, %c4, UNSIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  %sel = stablehlo.select %lt, %x, %c0 : tensor<4xi1>, tensor<4xi8>
  %r = stablehlo.remainder %sel, %c4 : tensor<4xi8>
  return %r : tensor<4xi8>
}

// CHECK-LABEL: func.func @select_signedness_mismatch_not_refined
// CHECK:         stablehlo.remainder

// -----

// Broadcasted scalar predicate refines a vector `select` using the scalar
// variable even across `broadcast_in_dim` of that scalar.
func.func @select_broadcasted_scalar_pred(%k: tensor<i64>) -> tensor<4xi64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %c0v = stablehlo.constant dense<0> : tensor<4xi64>
  %c4v = stablehlo.constant dense<4> : tensor<4xi64>
  %ge0 = stablehlo.compare GE, %k, %c0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
  %nn = stablehlo.select %ge0, %k, %c0 : tensor<i1>, tensor<i64>
  %lt4 = stablehlo.compare LT, %nn, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
  %pred = stablehlo.broadcast_in_dim %lt4, dims = [] : (tensor<i1>) -> tensor<4xi1>
  %kb = stablehlo.broadcast_in_dim %nn, dims = [] : (tensor<i64>) -> tensor<4xi64>
  %sel = stablehlo.select %pred, %kb, %c0v : tensor<4xi1>, tensor<4xi64>
  %r = stablehlo.remainder %sel, %c4v : tensor<4xi64>
  return %r : tensor<4xi64>
}

// CHECK-LABEL: func.func @select_broadcasted_scalar_pred
// CHECK-NOT:     stablehlo.remainder
