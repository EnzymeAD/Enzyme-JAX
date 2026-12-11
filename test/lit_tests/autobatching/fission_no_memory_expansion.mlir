// RUN: enzymexlamlir-opt --enzyme-hlo-opt="enable_auto_batching_passes=true" %s | FileCheck %s

// Regression test for Reactant.jl #3922: a carried array overwritten with a
// loop-invariant array becomes `select(iv == 0, x, y)` after while_licm.
// greedy_while_loop_batch_fission must not materialize a [trip_count, 3168]
// table across a surviving recurrence loop.
func.func @while_licm_select_recurrence(%x: tensor<3168xf32>, %y: tensor<3168xf32>, %z: tensor<3168xf32>) -> (tensor<3168xf32>, tensor<3168xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c37 = stablehlo.constant dense<37> : tensor<i64>
  %half = stablehlo.constant dense<5.000000e-01> : tensor<3168xf32>
  %0:3 = stablehlo.while(%iv = %c0, %cur_x = %x, %cur_z = %z) : tensor<i64>, tensor<3168xf32>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %c37 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %scaled = stablehlo.multiply %cur_z, %half : tensor<3168xf32>
    %next_z = stablehlo.add %scaled, %cur_x : tensor<3168xf32>
    stablehlo.return %next_iv, %y, %next_z : tensor<i64>, tensor<3168xf32>, tensor<3168xf32>
  }
  return %0#1, %0#2 : tensor<3168xf32>, tensor<3168xf32>
}

// CHECK-LABEL: func.func @while_licm_select_recurrence
// CHECK-NOT:     tensor<37x3168xf32>
// CHECK-NOT:     tensor<37xi1>
// CHECK:         stablehlo.while(%[[IV:.+]] = %{{.+}}, %[[Z:.+]] = %arg2)
// CHECK:         } do {
// CHECK:           %[[CMP:.+]] = stablehlo.compare EQ, %[[IV]], %{{.+}} : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK:           %[[SEL:.+]] = stablehlo.select %[[CMP]], %arg0, %arg1 : tensor<i1>, tensor<3168xf32>
// CHECK:           %[[MUL:.+]] = stablehlo.multiply %[[Z]], %{{.+}} : tensor<3168xf32>
// CHECK:           stablehlo.add %[[MUL]], %[[SEL]] : tensor<3168xf32>

// -----

// Same pattern with a climate-model-scale trip count (1.3M iterations): must
// stay O(1) in memory and compile immediately.
func.func @while_licm_select_large_trip_count(%x: tensor<3168xf32>, %y: tensor<3168xf32>, %z: tensor<3168xf32>) -> (tensor<3168xf32>, tensor<3168xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %cN = stablehlo.constant dense<1300000> : tensor<i64>
  %half = stablehlo.constant dense<5.000000e-01> : tensor<3168xf32>
  %0:3 = stablehlo.while(%iv = %c0, %cur_x = %x, %cur_z = %z) : tensor<i64>, tensor<3168xf32>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %cN : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %scaled = stablehlo.multiply %cur_z, %half : tensor<3168xf32>
    %next_z = stablehlo.add %scaled, %cur_x : tensor<3168xf32>
    stablehlo.return %next_iv, %y, %next_z : tensor<i64>, tensor<3168xf32>, tensor<3168xf32>
  }
  return %0#1, %0#2 : tensor<3168xf32>, tensor<3168xf32>
}

// CHECK-LABEL: func.func @while_licm_select_large_trip_count
// CHECK-NOT:     tensor<1300000x3168xf32>
// CHECK-NOT:     tensor<1300000xi1>
// CHECK:         stablehlo.while(%[[IV:.+]] = %{{.+}}, %[[Z:.+]] = %arg2)
// CHECK:         } do {
// CHECK:           %[[CMP:.+]] = stablehlo.compare EQ, %[[IV]], %{{.+}} : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK:           stablehlo.select %[[CMP]], %arg0, %arg1 : tensor<i1>, tensor<3168xf32>

// -----

// When the loop body is a pure reduction (`z += x`), hoisting eliminates the
// entire loop and folds away into O(1) memory and work.
func.func @while_licm_select_reduction(%x: tensor<3168xf32>, %y: tensor<3168xf32>, %z: tensor<3168xf32>) -> (tensor<3168xf32>, tensor<3168xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c37 = stablehlo.constant dense<37> : tensor<i64>
  %0:3 = stablehlo.while(%iv = %c0, %cur_x = %x, %cur_z = %z) : tensor<i64>, tensor<3168xf32>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %c37 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %next_z = stablehlo.add %cur_z, %cur_x : tensor<3168xf32>
    stablehlo.return %next_iv, %y, %next_z : tensor<i64>, tensor<3168xf32>, tensor<3168xf32>
  }
  return %0#1, %0#2 : tensor<3168xf32>, tensor<3168xf32>
}

// CHECK-LABEL: func.func @while_licm_select_reduction
// CHECK-NOT:     stablehlo.while
// CHECK:         stablehlo.multiply %arg1, %{{.+}} : tensor<3168xf32>
// CHECK:         return %arg1, %{{.+}} : tensor<3168xf32>, tensor<3168xf32>

// -----

// A non-reducible recurrence (`z = x - z`, with the carried value on the RHS
// of subtract) cannot be reduced, so `select(iv == 0, x, y)` must stay inside
// the loop.
func.func @non_reducible_rhs_sub(%x: tensor<3168xf32>, %y: tensor<3168xf32>, %z: tensor<3168xf32>) -> (tensor<3168xf32>, tensor<3168xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c37 = stablehlo.constant dense<37> : tensor<i64>
  %0:3 = stablehlo.while(%iv = %c0, %cur_x = %x, %cur_z = %z) : tensor<i64>, tensor<3168xf32>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %c37 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %next_z = stablehlo.subtract %cur_x, %cur_z : tensor<3168xf32>
    stablehlo.return %next_iv, %y, %next_z : tensor<i64>, tensor<3168xf32>, tensor<3168xf32>
  }
  return %0#1, %0#2 : tensor<3168xf32>, tensor<3168xf32>
}

// CHECK-LABEL: func.func @non_reducible_rhs_sub
// CHECK-NOT:     tensor<37x3168xf32>
// CHECK:         stablehlo.while(%[[IV:.+]] = %{{.+}}, %{{.+}} = %arg2)
// CHECK:         } do {
// CHECK:           %[[CMP:.+]] = stablehlo.compare EQ, %[[IV]]
// CHECK:           stablehlo.select %[[CMP]], %arg0, %arg1 : tensor<i1>, tensor<3168xf32>

// -----

// Even when the condition comes from an existing 1D slice `mask[t]`, selecting
// between loop-invariant arrays in a surviving loop must not expand a 1-byte
// slice into a [37, 3168] table.
func.func @mask_select_recurrence(%mask: tensor<37xi1>, %x: tensor<3168xf32>, %y: tensor<3168xf32>, %z: tensor<3168xf32>) -> tensor<3168xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c37 = stablehlo.constant dense<37> : tensor<i64>
  %half = stablehlo.constant dense<5.000000e-01> : tensor<3168xf32>
  %0:2 = stablehlo.while(%iv = %c0, %cur_z = %z) : tensor<i64>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %c37 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %ds = stablehlo.dynamic_slice %mask, %iv, sizes = [1] : (tensor<37xi1>, tensor<i64>) -> tensor<1xi1>
    %m = stablehlo.reshape %ds : (tensor<1xi1>) -> tensor<i1>
    %sel = stablehlo.select %m, %x, %y : tensor<i1>, tensor<3168xf32>
    %scaled = stablehlo.multiply %cur_z, %half : tensor<3168xf32>
    %next_z = stablehlo.add %scaled, %sel : tensor<3168xf32>
    stablehlo.return %next_iv, %next_z : tensor<i64>, tensor<3168xf32>
  }
  return %0#1 : tensor<3168xf32>
}

// CHECK-LABEL: func.func @mask_select_recurrence
// CHECK-NOT:     tensor<37x3168xf32>
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           stablehlo.dynamic_slice %arg0
// CHECK:           stablehlo.select %{{.+}}, %arg1, %arg2 : tensor<i1>, tensor<3168xf32>

// -----

// Scalar arithmetic on a 1D slice (`dt[t] + 1`) fits in the same [37] footprint
// and is hoisted, while broadcasting it to multiply a loop-invariant [3168]
// array stays inside the surviving loop.
func.func @scalar_schedule_broadcast_recurrence(%dt: tensor<37xf32>, %y: tensor<3168xf32>, %z: tensor<3168xf32>) -> tensor<3168xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c37 = stablehlo.constant dense<37> : tensor<i64>
  %one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %half = stablehlo.constant dense<5.000000e-01> : tensor<3168xf32>
  %0:2 = stablehlo.while(%iv = %c0, %cur_z = %z) : tensor<i64>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %c37 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %ds = stablehlo.dynamic_slice %dt, %iv, sizes = [1] : (tensor<37xf32>, tensor<i64>) -> tensor<1xf32>
    %s = stablehlo.reshape %ds : (tensor<1xf32>) -> tensor<f32>
    %s1 = stablehlo.add %s, %one : tensor<f32>
    %b = stablehlo.broadcast_in_dim %s1, dims = [] : (tensor<f32>) -> tensor<3168xf32>
    %p = stablehlo.multiply %b, %y : tensor<3168xf32>
    %scaled = stablehlo.multiply %cur_z, %half : tensor<3168xf32>
    %next_z = stablehlo.add %scaled, %p : tensor<3168xf32>
    stablehlo.return %next_iv, %next_z : tensor<i64>, tensor<3168xf32>
  }
  return %0#1 : tensor<3168xf32>
}

// CHECK-LABEL: func.func @scalar_schedule_broadcast_recurrence
// CHECK-NOT:     tensor<37x3168xf32>
// CHECK:         %[[SHIFTED:.+]] = stablehlo.add %arg0, %{{.+}} : tensor<37xf32>
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           %[[SLICE:.+]] = stablehlo.dynamic_slice %[[SHIFTED]]
// CHECK:           %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[SLICE]]
// CHECK:           stablehlo.multiply %[[BCAST]], %arg1 : tensor<3168xf32>

// -----

// Indirect lookup into a small invariant table (`table[month[t], :]`) inside a
// surviving loop must not be gathered into a [37, 3168] tensor.
func.func @table_lookup_recurrence(%month: tensor<37xi64>, %table: tensor<12x3168xf32>, %z: tensor<3168xf32>) -> tensor<3168xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c37 = stablehlo.constant dense<37> : tensor<i64>
  %half = stablehlo.constant dense<5.000000e-01> : tensor<3168xf32>
  %0:2 = stablehlo.while(%iv = %c0, %cur_z = %z) : tensor<i64>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %c37 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %ds = stablehlo.dynamic_slice %month, %iv, sizes = [1] : (tensor<37xi64>, tensor<i64>) -> tensor<1xi64>
    %idx = stablehlo.reshape %ds : (tensor<1xi64>) -> tensor<i64>
    %row = stablehlo.dynamic_slice %table, %idx, %c0, sizes = [1, 3168] : (tensor<12x3168xf32>, tensor<i64>, tensor<i64>) -> tensor<1x3168xf32>
    %row_flat = stablehlo.reshape %row : (tensor<1x3168xf32>) -> tensor<3168xf32>
    %scaled = stablehlo.multiply %cur_z, %half : tensor<3168xf32>
    %next_z = stablehlo.add %scaled, %row_flat : tensor<3168xf32>
    stablehlo.return %next_iv, %next_z : tensor<i64>, tensor<3168xf32>
  }
  return %0#1 : tensor<3168xf32>
}

// CHECK-LABEL: func.func @table_lookup_recurrence
// CHECK-NOT:     stablehlo.gather
// CHECK-NOT:     tensor<37x3168xf32>
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           stablehlo.dynamic_slice %arg0
// CHECK:           stablehlo.dynamic_slice %arg1

// -----

// Broadcasting the induction variable directly inside a surviving loop must not
// materialize a [37, 3168] tensor.
func.func @bcast_iv_recurrence(%z: tensor<3168xf32>) -> tensor<3168xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c37 = stablehlo.constant dense<37> : tensor<i64>
  %half = stablehlo.constant dense<5.000000e-01> : tensor<3168xf32>
  %0:2 = stablehlo.while(%iv = %c0, %cur_z = %z) : tensor<i64>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %c37 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %b = stablehlo.broadcast_in_dim %iv, dims = [] : (tensor<i64>) -> tensor<3168xi64>
    %f = stablehlo.convert %b : (tensor<3168xi64>) -> tensor<3168xf32>
    %scaled = stablehlo.multiply %cur_z, %half : tensor<3168xf32>
    %next_z = stablehlo.add %scaled, %f : tensor<3168xf32>
    stablehlo.return %next_iv, %next_z : tensor<i64>, tensor<3168xf32>
  }
  return %0#1 : tensor<3168xf32>
}

// CHECK-LABEL: func.func @bcast_iv_recurrence
// CHECK-NOT:     tensor<37x3168xi64>
// CHECK-NOT:     tensor<37x3168xf32>
// CHECK:         stablehlo.while(%[[IV:.+]] = %{{.+}}, %{{.+}} = %arg0)
// CHECK:         } do {
// CHECK:           stablehlo.broadcast_in_dim %[[IV]]

// -----

// When the operands of `select(iv == 0, a[t], b[t])` are already sliced from
// [37, 3168] tensors, hoisting replaces two per-iteration reads with one of
// the same size and remains profitable.
func.func @select_of_batched_slices(%a: tensor<37x3168xf32>, %b: tensor<37x3168xf32>, %z: tensor<3168xf32>) -> tensor<3168xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c37 = stablehlo.constant dense<37> : tensor<i64>
  %half = stablehlo.constant dense<5.000000e-01> : tensor<3168xf32>
  %0:2 = stablehlo.while(%iv = %c0, %cur_z = %z) : tensor<i64>, tensor<3168xf32>
  cond {
    %cond = stablehlo.compare LT, %iv, %c37 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_iv = stablehlo.add %iv, %c1 : tensor<i64>
    %cmp = stablehlo.compare EQ, %iv, %c0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    %da = stablehlo.dynamic_slice %a, %iv, %c0, sizes = [1, 3168] : (tensor<37x3168xf32>, tensor<i64>, tensor<i64>) -> tensor<1x3168xf32>
    %ra = stablehlo.reshape %da : (tensor<1x3168xf32>) -> tensor<3168xf32>
    %db = stablehlo.dynamic_slice %b, %iv, %c0, sizes = [1, 3168] : (tensor<37x3168xf32>, tensor<i64>, tensor<i64>) -> tensor<1x3168xf32>
    %rb = stablehlo.reshape %db : (tensor<1x3168xf32>) -> tensor<3168xf32>
    %sel = stablehlo.select %cmp, %ra, %rb : tensor<i1>, tensor<3168xf32>
    %scaled = stablehlo.multiply %cur_z, %half : tensor<3168xf32>
    %next_z = stablehlo.add %scaled, %sel : tensor<3168xf32>
    stablehlo.return %next_iv, %next_z : tensor<i64>, tensor<3168xf32>
  }
  return %0#1 : tensor<3168xf32>
}

// CHECK-LABEL: func.func @select_of_batched_slices
// CHECK:         %[[S0:.+]] = stablehlo.slice %arg0 [0:1, 0:3168]
// CHECK:         %[[S1:.+]] = stablehlo.slice %arg1 [1:37, 0:3168]
// CHECK:         %[[CAT:.+]] = stablehlo.concatenate %[[S0]], %[[S1]], dim = 0 : (tensor<1x3168xf32>, tensor<36x3168xf32>) -> tensor<37x3168xf32>
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           stablehlo.dynamic_slice %[[CAT]]
// CHECK-NOT:       stablehlo.select

// -----

// Regression test for Enzyme-JAX #3965: an induction-variable-dependent scalar
// weight (`w = ifelse(k <= 100, 1.0, 0.0)`) multiplied by a loop-invariant
// array inside a surviving recurrence loop must not materialize either a
// [300, 32, 64] stack or a [300] weight vector.
func.func @induction_weight_window(%x: tensor<32x64xf64>, %d: tensor<32x64xf64>) -> tensor<32x64xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %cn = stablehlo.constant dense<300> : tensor<i64>
  %c100 = stablehlo.constant dense<100> : tensor<i64>
  %one = stablehlo.constant dense<1.000000e+00> : tensor<f64>
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f64>
  %dt = stablehlo.constant dense<1.000000e-02> : tensor<32x64xf64>
  %0:2 = stablehlo.while(%i = %c0, %xi = %x) : tensor<i64>, tensor<32x64xf64>
  cond {
    %c = stablehlo.compare LT, %i, %cn : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %k = stablehlo.add %i, %c1 : tensor<i64>
    %cmp = stablehlo.compare LE, %k, %c100 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    %w = stablehlo.select %cmp, %one, %zero : tensor<i1>, tensor<f64>
    %wb = stablehlo.broadcast_in_dim %w, dims = [] : (tensor<f64>) -> tensor<32x64xf64>
    %wd = stablehlo.multiply %wb, %d : tensor<32x64xf64>
    %xx = stablehlo.multiply %xi, %xi : tensor<32x64xf64>
    %s = stablehlo.subtract %wd, %xx : tensor<32x64xf64>
    %s2 = stablehlo.multiply %dt, %s : tensor<32x64xf64>
    %xn = stablehlo.add %xi, %s2 : tensor<32x64xf64>
    stablehlo.return %k, %xn : tensor<i64>, tensor<32x64xf64>
  }
  return %0#1 : tensor<32x64xf64>
}

// CHECK-LABEL: func.func @induction_weight_window
// CHECK-NOT:     tensor<300x32x64xf64>
// CHECK-NOT:     tensor<300xf64>
// CHECK-NOT:     tensor<300xi1>
// CHECK:         stablehlo.while
// CHECK:         } do {
// CHECK:           %[[CMP:.+]] = stablehlo.compare
// CHECK:           %[[W:.+]] = stablehlo.select %[[CMP]]
// CHECK:           %[[WB:.+]] = stablehlo.broadcast_in_dim %[[W]]
// CHECK:           stablehlo.multiply %[[WB]], %arg1 : tensor<32x64xf64>
