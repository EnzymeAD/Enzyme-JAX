// RUN: enzymexlamlir-opt --split-input-file --distributed-import-operators %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-import-operators --chlo-legalize-to-stablehlo %s | FileCheck %s --check-prefix=NOWHILE

// distributed-import-operators reads a prefix-sum reduce_window and an add
// chlo.scan as an add scan, with the scanned dimension first and batch after.
// Importing a chlo.scan before CHLO legalization keeps it from becoming a
// sequential while loop.

// JAX's CPU jnp.cumsum(x, axis=1): batch before the scanned dimension.
// CHECK-LABEL: func.func @cumsum_jax_cpu
// CHECK-SAME: (%[[X:.*]]: tensor<4x16xf32>)
// CHECK-NOT: stablehlo.reduce_window
// CHECK: %[[T:.*]] = stablehlo.transpose %[[X]], dims = [1, 0]
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[T]]) roles <([i, j])->([i, j]) {i=16, j=4}> params {monoid = "add"}
// CHECK: %[[R:.*]] = stablehlo.transpose %[[S]], dims = [1, 0]
// CHECK: return %[[R]]
func.func @cumsum_jax_cpu(%arg0: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<f32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1, 1>, padding = dense<[[0, 0], [15, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 1, 16>, window_strides = array<i64: 1, 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4x16xf32>, tensor<f32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// lax.cumsum(x, axis=0, reverse=True): padding (0, 15) makes a reverse scan,
// between two reverses; batch after.
// CHECK-LABEL: func.func @cumsum_reverse_batch_after
// CHECK-SAME: (%[[X:.*]]: tensor<16x4xf32>)
// CHECK: %[[F:.*]] = stablehlo.reverse %[[X]], dims = [0]
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[F]]) roles <([i, j])->([i, j]) {i=16, j=4}> params {monoid = "add"}
// CHECK: %[[R:.*]] = stablehlo.reverse %[[S]], dims = [0]
// CHECK: return %[[R]]
func.func @cumsum_reverse_batch_after(%arg0: tensor<16x4xf32>) -> tensor<16x4xf32> {
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{base_dilations = array<i64: 1, 1>, padding = dense<[[0, 15], [0, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 16, 1>, window_strides = array<i64: 1, 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16x4xf32>, tensor<f32>) -> tensor<16x4xf32>
  return %0 : tensor<16x4xf32>
}

// -----

// JAX's CUDA jnp.cumsum(x, axis=1), a chlo.scan: batch before.
// CHECK-LABEL: func.func @cumsum_jax_cuda
// CHECK-SAME: (%[[X:.*]]: tensor<4x16xf32>)
// CHECK-NOT: chlo.scan
// CHECK: %[[T:.*]] = stablehlo.transpose %[[X]], dims = [1, 0]
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[T]]) roles <([i, j])->([i, j]) {i=16, j=4}> params {monoid = "add"}
// CHECK: %[[R:.*]] = stablehlo.transpose %[[S]], dims = [1, 0]
// CHECK: return %[[R]]
// NOWHILE-LABEL: func.func @cumsum_jax_cuda
// NOWHILE-NOT: stablehlo.while
func.func @cumsum_jax_cuda(%arg0: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
  %1:2 = chlo.scan(%arg0) inits (%0) dimension=1 attributes {is_associative = true, is_reverse = false} {
  ^bb0(%input: tensor<4xf32>, %carry: tensor<4xf32>):
    %2 = stablehlo.add %input, %carry : tensor<4xf32>
    stablehlo.return %2, %2 : tensor<4xf32>, tensor<4xf32>
  } : (tensor<4x16xf32>, tensor<4xf32>) -> (tensor<4x16xf32>, tensor<4xf32>)
  return %1#0 : tensor<4x16xf32>
}

// -----

// A reverse chlo.scan, batch after: a scan between two reverses.
// CHECK-LABEL: func.func @chlo_scan_reverse_batch_after
// CHECK-SAME: (%[[X:.*]]: tensor<16x4xf32>)
// CHECK: %[[F:.*]] = stablehlo.reverse %[[X]], dims = [0]
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[F]]) roles <([i, j])->([i, j]) {i=16, j=4}> params {monoid = "add"}
// CHECK: %[[R:.*]] = stablehlo.reverse %[[S]], dims = [0]
// CHECK: return %[[R]]
// NOWHILE-LABEL: func.func @chlo_scan_reverse_batch_after
// NOWHILE-NOT: stablehlo.while
func.func @chlo_scan_reverse_batch_after(%arg0: tensor<16x4xf32>) -> tensor<16x4xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<4xf32>
  %1:2 = chlo.scan(%arg0) inits (%0) dimension=0 attributes {is_associative = true, is_reverse = true} {
  ^bb0(%input: tensor<4xf32>, %carry: tensor<4xf32>):
    %2 = stablehlo.add %input, %carry : tensor<4xf32>
    stablehlo.return %2, %2 : tensor<4xf32>, tensor<4xf32>
  } : (tensor<16x4xf32>, tensor<4xf32>) -> (tensor<16x4xf32>, tensor<4xf32>)
  return %1#0 : tensor<16x4xf32>
}

// -----

// A -0.0 init is the add identity too.
// CHECK-LABEL: func.func @cumsum_negative_zero_init
// CHECK: distributed.Term "scan"
func.func @cumsum_negative_zero_init(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %init = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{padding = dense<[[15, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 16>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xf32>, tensor<f32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A complex chlo.scan from a zero complex init.
// CHECK-LABEL: func.func @chlo_scan_complex
// CHECK: distributed.Term "scan"
// CHECK-SAME: complex<f32>
func.func @chlo_scan_complex(%arg0: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %zero = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  %1:2 = chlo.scan(%arg0) inits (%zero) dimension=0 attributes {is_associative = true, is_reverse = false} {
  ^bb0(%input: tensor<complex<f32>>, %carry: tensor<complex<f32>>):
    %2 = stablehlo.add %input, %carry : tensor<complex<f32>>
    stablehlo.return %2, %2 : tensor<complex<f32>>, tensor<complex<f32>>
  } : (tensor<16xcomplex<f32>>, tensor<complex<f32>>) -> (tensor<16xcomplex<f32>>, tensor<complex<f32>>)
  return %1#0 : tensor<16xcomplex<f32>>
}
