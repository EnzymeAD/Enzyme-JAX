// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-import-operators %s | FileCheck %s

// Ops that resemble a grammar kind but miss one of the conditions that
// distributed-import-operators matches them on: each is warned about, naming
// the condition, and left untouched. Ops that don't resemble a kind stay
// silent and untouched.

// JAX's float jnp.sort, with its canonicalizing TOTALORDER comparator.
// CHECK-LABEL: func.func @negative_sort_float
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_float(%arg0: tensor<4x16xf32>) -> tensor<4x16xf32> {
  // expected-warning @+1 {{not imported as a distributed sort: float sorts are not imported until the sort base cases order NaNs and signed zeros as JAX does}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 1 : i64, is_stable = true}> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.compare EQ, %arg1, %cst, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %2 = stablehlo.select %1, %cst, %arg1 : tensor<i1>, tensor<f32>
    %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %cst_1 = stablehlo.constant dense<0x7FC00000> : tensor<f32>
    %4 = stablehlo.select %3, %cst_1, %2 : tensor<i1>, tensor<f32>
    %5 = stablehlo.compare EQ, %arg2, %cst, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %6 = stablehlo.select %5, %cst, %arg2 : tensor<i1>, tensor<f32>
    %7 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %8 = stablehlo.select %7, %cst_1, %6 : tensor<i1>, tensor<f32>
    %9 = stablehlo.compare LT, %4, %8, TOTALORDER : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %9 : tensor<i1>
  }) : (tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// A float sort with a plain LT comparator is declined for the same reason.
// CHECK-LABEL: func.func @negative_sort_float_plain
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_float_plain(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  // expected-warning @+1 {{float sorts are not imported}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.compare LT, %arg1, %arg2 : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A key/value sort, as argsort writes it: payloads are not imported.
// CHECK-LABEL: func.func @negative_sort_payload
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_payload(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  %iota = stablehlo.iota dim = 0 : tensor<16xi32>
  // expected-warning @+1 {{not imported as a distributed sort: it sorts 2 operands, as a key/value sort does, and the sort kind has one}}
  %0:2 = "stablehlo.sort"(%arg0, %iota) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>, %arg3: tensor<i32>, %arg4: tensor<i32>):
    %1 = stablehlo.compare LT, %arg1, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>, tensor<16xi32>) -> (tensor<16xi32>, tensor<16xi32>)
  return %0#1 : tensor<16xi32>
}

// -----

// A comparator whose arguments are swapped.
// CHECK-LABEL: func.func @negative_sort_swapped_arguments
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_swapped_arguments(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{not imported as a distributed sort: its comparator is not one LT or GT compare of its two arguments in order}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare LT, %arg2, %arg1, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// A comparator with another direction.
// CHECK-LABEL: func.func @negative_sort_other_direction
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_other_direction(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{its comparator is not one LT or GT compare}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare LE, %arg1, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// A signed integer compared as UNSIGNED, which is not the element type's own
// order.
// CHECK-LABEL: func.func @negative_sort_other_compare_type
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_other_compare_type(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{its comparator is not one LT or GT compare}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.compare LT, %arg1, %arg2, UNSIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// A comparator that computes more than the one compare.
// CHECK-LABEL: func.func @negative_sort_composed_comparator
// CHECK: stablehlo.sort
// CHECK-NOT: distributed.Term
func.func @negative_sort_composed_comparator(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  // expected-warning @+1 {{its comparator is not one LT or GT compare}}
  %0 = "stablehlo.sort"(%arg0) <{dimension = 0 : i64}> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %n = stablehlo.negate %arg1 : tensor<i32>
    %1 = stablehlo.compare LT, %n, %arg2, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) : (tensor<16xi32>) -> tensor<16xi32>
  return %0 : tensor<16xi32>
}

// -----

// A full window whose padding is neither a prefix's nor a suffix's.
// CHECK-LABEL: func.func @negative_cumsum_padding
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_cumsum_padding(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  // expected-warning @+1 {{not imported as a distributed scan: its padding along dimension 0 is (14, 1), expected (15, 0) or (0, 15) along dimension 0, and 0 elsewhere}}
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1>, padding = dense<[[14, 1]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 16>, window_strides = array<i64: 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xf32>, tensor<f32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A full window with a stride of 2.
// CHECK-LABEL: func.func @negative_cumsum_stride
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_cumsum_stride(%arg0: tensor<16xf32>) -> tensor<8xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  // expected-warning @+1 {{its strides and dilations are not all 1}}
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1>, padding = dense<[[15, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 16>, window_strides = array<i64: 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xf32>, tensor<f32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A full window along one dimension that also spans two elements of another.
// CHECK-LABEL: func.func @negative_cumsum_box
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_cumsum_box(%arg0: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  // expected-warning @+1 {{its window spans dimension 1 and has extent 2 along dimension 0, expected 1}}
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1, 1>, padding = dense<[[1, 0], [15, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 2, 16>, window_strides = array<i64: 1, 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4x16xf32>, tensor<f32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// A prefix sum from a nonzero init.
// CHECK-LABEL: func.func @negative_cumsum_init
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_cumsum_init(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %init = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  // expected-warning @+1 {{its init is not a zero constant}}
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1>, padding = dense<[[15, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 16>, window_strides = array<i64: 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xf32>, tensor<f32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// JAX's cumprod, a mul reduce_window, doesn't resemble a scan: no warning.
// CHECK-LABEL: func.func @negative_cumprod_silent
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_cumprod_silent(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %init = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1>, padding = dense<[[15, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 16>, window_strides = array<i64: 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.multiply %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xf32>, tensor<f32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// JAX's cummax, a max reduce_window, doesn't resemble a scan: no warning.
// CHECK-LABEL: func.func @negative_cummax_silent
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_cummax_silent(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1>, padding = dense<[[15, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 16>, window_strides = array<i64: 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.maximum %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xf32>, tensor<f32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A sliding-window sum whose window spans no whole dimension: no warning.
// CHECK-LABEL: func.func @negative_window_sum_silent
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_window_sum_silent(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1>, padding = dense<[[1, 1]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 3>, window_strides = array<i64: 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xf32>, tensor<f32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A chlo.scan whose carry, the total, is used.
// CHECK-LABEL: func.func @negative_chlo_scan_carry_used
// CHECK: chlo.scan
// CHECK-NOT: distributed.Term
func.func @negative_chlo_scan_carry_used(%arg0: tensor<16xf32>) -> (tensor<16xf32>, tensor<f32>) {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  // expected-warning @+1 {{not imported as a distributed scan: its carry result is used}}
  %1:2 = chlo.scan(%arg0) inits (%0) dimension=0 attributes {is_associative = true, is_reverse = false} {
  ^bb0(%input: tensor<f32>, %carry: tensor<f32>):
    %2 = stablehlo.add %input, %carry : tensor<f32>
    stablehlo.return %2, %2 : tensor<f32>, tensor<f32>
  } : (tensor<16xf32>, tensor<f32>) -> (tensor<16xf32>, tensor<f32>)
  return %1#0, %1#1 : tensor<16xf32>, tensor<f32>
}

// -----

// A chlo.scan from a nonzero init.
// CHECK-LABEL: func.func @negative_chlo_scan_init
// CHECK: chlo.scan
// CHECK-NOT: distributed.Term
func.func @negative_chlo_scan_init(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  // expected-warning @+1 {{its init is not a zero constant}}
  %1:2 = chlo.scan(%arg0) inits (%0) dimension=0 attributes {is_associative = true, is_reverse = false} {
  ^bb0(%input: tensor<f32>, %carry: tensor<f32>):
    %2 = stablehlo.add %input, %carry : tensor<f32>
    stablehlo.return %2, %2 : tensor<f32>, tensor<f32>
  } : (tensor<16xf32>, tensor<f32>) -> (tensor<16xf32>, tensor<f32>)
  return %1#0 : tensor<16xf32>
}

// -----

// A chlo.scan whose body returns its input as the carry.
// CHECK-LABEL: func.func @negative_chlo_scan_body
// CHECK: chlo.scan
// CHECK-NOT: distributed.Term
func.func @negative_chlo_scan_body(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  // expected-warning @+1 {{its body doesn't return the sum of its input and carry as both output and carry}}
  %1:2 = chlo.scan(%arg0) inits (%0) dimension=0 attributes {is_associative = true, is_reverse = false} {
  ^bb0(%input: tensor<f32>, %carry: tensor<f32>):
    %2 = stablehlo.add %input, %carry : tensor<f32>
    stablehlo.return %2, %input : tensor<f32>, tensor<f32>
  } : (tensor<16xf32>, tensor<f32>) -> (tensor<16xf32>, tensor<f32>)
  return %1#0 : tensor<16xf32>
}

// -----

// A chlo.scan of two inputs.
// CHECK-LABEL: func.func @negative_chlo_scan_two_inputs
// CHECK: chlo.scan
// CHECK-NOT: distributed.Term
func.func @negative_chlo_scan_two_inputs(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // expected-warning @+1 {{not imported as a distributed scan: it scans 2 inputs, and the scan kind has one}}
  %1:4 = chlo.scan(%arg0, %arg1) inits (%cst, %cst) dimension=0 attributes {is_associative = true, is_reverse = false} {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>, %c: tensor<f32>, %d: tensor<f32>):
    %2 = stablehlo.add %a, %c : tensor<f32>
    %3 = stablehlo.add %b, %d : tensor<f32>
    stablehlo.return %2, %3, %2, %3 : tensor<f32>, tensor<f32>, tensor<f32>, tensor<f32>
  } : (tensor<16xf32>, tensor<16xf32>, tensor<f32>, tensor<f32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<f32>, tensor<f32>)
  return %1#0 : tensor<16xf32>
}

// -----

// A chlo.scan of a dynamically shaped tensor.
// CHECK-LABEL: func.func @negative_chlo_scan_dynamic
// CHECK: chlo.scan
// CHECK-NOT: distributed.Term
func.func @negative_chlo_scan_dynamic(%arg0: tensor<?xf32>) -> tensor<?xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // expected-warning @+1 {{its input and output are one statically shaped tensor type}}
  %1:2 = chlo.scan(%arg0) inits (%cst) dimension=0 attributes {is_associative = true, is_reverse = false} {
  ^bb0(%input: tensor<f32>, %carry: tensor<f32>):
    %2 = stablehlo.add %input, %carry : tensor<f32>
    stablehlo.return %2, %2 : tensor<f32>, tensor<f32>
  } : (tensor<?xf32>, tensor<f32>) -> (tensor<?xf32>, tensor<f32>)
  return %1#0 : tensor<?xf32>
}

// -----

// A cumsum that promotes bf16 data through an f32 init and body: the term
// would change the element type, so it is a near-miss.
// CHECK-LABEL: func.func @negative_cumsum_promoting
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_cumsum_promoting(%arg0: tensor<16xbf16>) -> tensor<16xf32> {
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // expected-warning @+1 {{not imported as a distributed scan: its result type differs from its operand's, so it promotes the elements}}
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{padding = dense<[[15, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 16>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xbf16>, tensor<f32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A global sum pool, a full window without padding, is a reduction and stays
// silent.
// CHECK-LABEL: func.func @negative_global_pool_silent
// CHECK: stablehlo.reduce_window
// CHECK-NOT: distributed.Term
func.func @negative_global_pool_silent(%arg0: tensor<8x7x7x4xf32>) -> tensor<8x1x1x4xf32> {
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{window_dimensions = array<i64: 1, 7, 7, 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<8x7x7x4xf32>, tensor<f32>) -> tensor<8x1x1x4xf32>
  return %0 : tensor<8x1x1x4xf32>
}

// -----

// A chlo.scan whose body multiplies, a cumprod, stays silent.
// CHECK-LABEL: func.func @negative_chlo_scan_cumprod_silent
// CHECK: chlo.scan
// CHECK-NOT: distributed.Term
func.func @negative_chlo_scan_cumprod_silent(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %1:2 = chlo.scan(%arg0) inits (%one) dimension=0 attributes {is_associative = true, is_reverse = false} {
  ^bb0(%input: tensor<f32>, %carry: tensor<f32>):
    %2 = stablehlo.multiply %input, %carry : tensor<f32>
    stablehlo.return %2, %2 : tensor<f32>, tensor<f32>
  } : (tensor<16xf32>, tensor<f32>) -> (tensor<16xf32>, tensor<f32>)
  return %1#0 : tensor<16xf32>
}

// -----

// A tridiagonal_solve of dynamic shapes.
// CHECK-LABEL: func.func @negative_tridiagonal_dynamic
// CHECK: enzymexla.linalg.tridiagonal_solve
// CHECK-NOT: distributed.Term
func.func @negative_tridiagonal_dynamic(%dl: tensor<?xf32>, %d: tensor<?xf32>, %du: tensor<?xf32>, %b: tensor<?x1xf32>) -> tensor<?x1xf32> {
  // expected-warning @+1 {{not imported as a distributed tridiagonal: its operands and results are statically shaped tensors}}
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>, tensor<?x1xf32>) -> (tensor<?x1xf32>, tensor<i32>)
  return %x : tensor<?x1xf32>
}

// -----

// A tridiagonal_solve of integers.
// CHECK-LABEL: func.func @negative_tridiagonal_integer
// CHECK: enzymexla.linalg.tridiagonal_solve
// CHECK-NOT: distributed.Term
func.func @negative_tridiagonal_integer(%dl: tensor<8xi32>, %d: tensor<8xi32>, %du: tensor<8xi32>, %b: tensor<8x1xi32>) -> tensor<8x1xi32> {
  // expected-warning @+1 {{not imported as a distributed tridiagonal: its elements are floats or complex floats, found i32}}
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8x1xi32>) -> (tensor<8x1xi32>, tensor<i32>)
  return %x : tensor<8x1xi32>
}

// -----

// A tridiagonal_solve with real diagonals and a complex right-hand side.
// CHECK-LABEL: func.func @negative_tridiagonal_mixed_elements
// CHECK: enzymexla.linalg.tridiagonal_solve
// CHECK-NOT: distributed.Term
func.func @negative_tridiagonal_mixed_elements(%dl: tensor<8xf32>, %d: tensor<8xf32>, %du: tensor<8xf32>, %b: tensor<8x1xcomplex<f32>>) -> tensor<8x1xcomplex<f32>> {
  // expected-warning @+1 {{not imported as a distributed tridiagonal: its diagonals' element type differs from the right-hand side's}}
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8x1xcomplex<f32>>) -> (tensor<8x1xcomplex<f32>>, tensor<i32>)
  return %x : tensor<8x1xcomplex<f32>>
}

// -----

// A tridiagonal_solve with no systems.
// CHECK-LABEL: func.func @negative_tridiagonal_empty
// CHECK: enzymexla.linalg.tridiagonal_solve
// CHECK-NOT: distributed.Term
func.func @negative_tridiagonal_empty(%dl: tensor<0x8xf32>, %d: tensor<0x8xf32>, %du: tensor<0x8xf32>, %b: tensor<0x8x1xf32>) -> tensor<0x8x1xf32> {
  // expected-warning @+1 {{not imported as a distributed tridiagonal: it solves no system}}
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<0x8xf32>, tensor<0x8xf32>, tensor<0x8xf32>, tensor<0x8x1xf32>) -> (tensor<0x8x1xf32>, tensor<0xi32>)
  return %x : tensor<0x8x1xf32>
}

// -----

// An enzymexla.rotate of dynamic shape.
// CHECK-LABEL: func.func @negative_rotate_dynamic
// CHECK: enzymexla.rotate
// CHECK-NOT: distributed.Term
func.func @negative_rotate_dynamic(%x: tensor<?xf32>) -> tensor<?xf32> {
  // expected-warning @+1 {{not imported as a distributed rotate: its operands and result are statically shaped tensors}}
  %0 = "enzymexla.rotate"(%x) <{amount = 1 : i32, dimension = 0 : i32}> : (tensor<?xf32>) -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

// An enzymexla.rotate along a dimension its operand doesn't have, which the
// op itself doesn't check.
// CHECK-LABEL: func.func @negative_rotate_dimension_out_of_range
// CHECK: enzymexla.rotate
// CHECK-NOT: distributed.Term
func.func @negative_rotate_dimension_out_of_range(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-warning @+1 {{not imported as a distributed rotate: its dimension 1 is not a dimension of its rank 1 operand}}
  %0 = "enzymexla.rotate"(%x) <{amount = 1 : i32, dimension = 1 : i32}> : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// An enzymexla.rotate by the whole extent or more.
// CHECK-LABEL: func.func @negative_rotate_amount_whole_extent
// CHECK: enzymexla.rotate
// CHECK-NOT: distributed.Term
func.func @negative_rotate_amount_whole_extent(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-warning @+1 {{not imported as a distributed rotate: its amount is 16, expected from 1 to 15, one less than its dimension's extent}}
  %0 = "enzymexla.rotate"(%x) <{amount = 16 : i32, dimension = 0 : i32}> : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// An enzymexla.rotate by a negative amount.
// CHECK-LABEL: func.func @negative_rotate_amount_negative
// CHECK: enzymexla.rotate
// CHECK-NOT: distributed.Term
func.func @negative_rotate_amount_negative(%x: tensor<16xf32>) -> tensor<16xf32> {
  // expected-warning @+1 {{not imported as a distributed rotate: its amount is -1, expected from 1 to 15, one less than its dimension's extent}}
  %0 = "enzymexla.rotate"(%x) <{amount = -1 : i32, dimension = 0 : i32}> : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// An enzymexla.rotate of an operand with no elements.
// CHECK-LABEL: func.func @negative_rotate_no_elements
// CHECK: enzymexla.rotate
// CHECK-NOT: distributed.Term
func.func @negative_rotate_no_elements(%x: tensor<16x0xf32>) -> tensor<16x0xf32> {
  // expected-warning @+1 {{not imported as a distributed rotate: its operand has no elements}}
  %0 = "enzymexla.rotate"(%x) <{amount = 1 : i32, dimension = 0 : i32}> : (tensor<16x0xf32>) -> tensor<16x0xf32>
  return %0 : tensor<16x0xf32>
}

// -----

// An enzymexla.rotate by 0 is no rotation: it is left to the op's folder,
// with no warning.
// CHECK-LABEL: func.func @negative_rotate_amount_zero
// CHECK: enzymexla.rotate
// CHECK-NOT: distributed.Term
func.func @negative_rotate_amount_zero(%x: tensor<16xf32>) -> tensor<16xf32> {
  %0 = "enzymexla.rotate"(%x) <{amount = 0 : i32, dimension = 0 : i32}> : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A slice pair rotating a tensor with no elements.
// CHECK-LABEL: func.func @negative_sliced_rotate_no_elements
// CHECK: stablehlo.concatenate
// CHECK-NOT: distributed.Term
func.func @negative_sliced_rotate_no_elements(%x: tensor<16x0xf32>) -> tensor<16x0xf32> {
  %0 = stablehlo.slice %x [1:16, 0:0] : (tensor<16x0xf32>) -> tensor<15x0xf32>
  %1 = stablehlo.slice %x [0:1, 0:0] : (tensor<16x0xf32>) -> tensor<1x0xf32>
  // expected-warning @+1 {{not imported as a distributed rotate: its operand has no elements}}
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<15x0xf32>, tensor<1x0xf32>) -> tensor<16x0xf32>
  return %2 : tensor<16x0xf32>
}
