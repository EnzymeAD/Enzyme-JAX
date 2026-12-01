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

// -----

// Reactant's interface transposes: a field laid out (z, y, x) is reversed
// into the op's order, scanned along its last dimension (z), and reversed
// back. The term reads the field as it is and its output replaces the
// restoring transpose, so no transpose is left.
// CHECK-LABEL: func.func @read_through_reverse_all
// CHECK-SAME: (%[[X:.*]]: tensor<8x16x4xf32>)
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[X]]) roles <([i, j, k])->([i, j, k]) {i=8, j=16, k=4}>
// CHECK-NOT: stablehlo.transpose
// CHECK: return %[[S]]
func.func @read_through_reverse_all(%x: tensor<8x16x4xf32>) -> tensor<8x16x4xf32> {
  %t = stablehlo.transpose %x, dims = [2, 1, 0] : (tensor<8x16x4xf32>) -> tensor<4x16x8xf32>
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%t, %init) <{padding = dense<[[0, 0], [0, 0], [7, 0]]> : tensor<3x2xi64>, window_dimensions = array<i64: 1, 1, 8>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4x16x8xf32>, tensor<f32>) -> tensor<4x16x8xf32>
  %r = stablehlo.transpose %0, dims = [2, 1, 0] : (tensor<4x16x8xf32>) -> tensor<8x16x4xf32>
  return %r : tensor<8x16x4xf32>
}

// -----

// JAX's jnp.moveaxis of the scanned dimension to the last place and back: no
// transpose is left.
// CHECK-LABEL: func.func @read_through_moveaxis
// CHECK-SAME: (%[[X:.*]]: tensor<16x4x8xf32>)
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[X]]) roles <([i, j, k])->([i, j, k]) {i=16, j=4, k=8}>
// CHECK-NOT: stablehlo.transpose
// CHECK: return %[[S]]
func.func @read_through_moveaxis(%x: tensor<16x4x8xf32>) -> tensor<16x4x8xf32> {
  %t = stablehlo.transpose %x, dims = [1, 2, 0] : (tensor<16x4x8xf32>) -> tensor<4x8x16xf32>
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%t, %init) <{padding = dense<[[0, 0], [0, 0], [15, 0]]> : tensor<3x2xi64>, window_dimensions = array<i64: 1, 1, 16>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4x8x16xf32>, tensor<f32>) -> tensor<4x8x16xf32>
  %r = stablehlo.transpose %0, dims = [2, 0, 1] : (tensor<4x8x16xf32>) -> tensor<16x4x8xf32>
  return %r : tensor<16x4x8xf32>
}

// -----

// A transpose read through that has another user stays for that user, and a
// result with more than one user is restored to the op's layout.
// CHECK-LABEL: func.func @read_through_shared_transpose
// CHECK-SAME: (%[[X:.*]]: tensor<16x4xf32>)
// CHECK: %[[T:.*]] = stablehlo.transpose %[[X]], dims = [1, 0]
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[X]]) roles <([i, j])->([i, j]) {i=16, j=4}>
// CHECK: %[[R:.*]] = stablehlo.transpose %[[S]], dims = [1, 0]
// CHECK: stablehlo.negate %[[R]]
// CHECK: return %[[T]], %[[R]]
func.func @read_through_shared_transpose(%x: tensor<16x4xf32>) -> (tensor<4x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>) {
  %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%t, %init) <{padding = dense<[[0, 0], [15, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 16>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4x16xf32>, tensor<f32>) -> tensor<4x16xf32>
  %n = stablehlo.negate %0 : tensor<4x16xf32>
  return %t, %0, %n : tensor<4x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>
}

// -----

// A broadcast_in_dim that permutes and inserts a dimension of extent 1, and
// the complex of a value's real and imaginary parts, are read through too:
// the term reads the field directly.
// CHECK-LABEL: func.func @read_through_unit_broadcast
// CHECK-SAME: (%[[X:.*]]: tensor<8x16xcomplex<f32>>)
// CHECK-NOT: stablehlo.broadcast_in_dim
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[X]]) roles <([i, j])->([i, j]) {i=8, j=16}>
// CHECK: %[[A:.*]] = stablehlo.reshape %[[S]] : (tensor<8x16xcomplex<f32>>) -> tensor<8x16x1xcomplex<f32>>
// CHECK: %[[R:.*]] = stablehlo.transpose %[[A]], dims = [1, 0, 2]
// CHECK: return %[[R]]
func.func @read_through_unit_broadcast(%x: tensor<8x16xcomplex<f32>>) -> tensor<16x8x1xcomplex<f32>> {
  %t = stablehlo.broadcast_in_dim %x, dims = [1, 0] : (tensor<8x16xcomplex<f32>>) -> tensor<16x8x1xcomplex<f32>>
  %re = stablehlo.real %t : (tensor<16x8x1xcomplex<f32>>) -> tensor<16x8x1xf32>
  %im = stablehlo.imag %t : (tensor<16x8x1xcomplex<f32>>) -> tensor<16x8x1xf32>
  %c = stablehlo.complex %re, %im : tensor<16x8x1xcomplex<f32>>
  %init = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  %0 = "stablehlo.reduce_window"(%c, %init) <{padding = dense<[[0, 0], [7, 0], [0, 0]]> : tensor<3x2xi64>, window_dimensions = array<i64: 1, 8, 1>}> ({
  ^bb0(%a: tensor<complex<f32>>, %b: tensor<complex<f32>>):
    %s = stablehlo.add %a, %b : tensor<complex<f32>>
    stablehlo.return %s : tensor<complex<f32>>
  }) : (tensor<16x8x1xcomplex<f32>>, tensor<complex<f32>>) -> tensor<16x8x1xcomplex<f32>>
  return %0 : tensor<16x8x1xcomplex<f32>>
}

// -----

// A broadcast that adds elements is not read through.
// CHECK-LABEL: func.func @no_read_through_broadcast
// CHECK: %[[B:.*]] = stablehlo.broadcast_in_dim
// CHECK: %[[T:.*]] = stablehlo.transpose %[[B]], dims = [1, 0]
// CHECK: distributed.Term "scan"(%[[T]])
func.func @no_read_through_broadcast(%x: tensor<16xf32>) -> tensor<4x16xf32> {
  %t = stablehlo.broadcast_in_dim %x, dims = [1] : (tensor<16xf32>) -> tensor<4x16xf32>
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%t, %init) <{padding = dense<[[0, 0], [15, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 16>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4x16xf32>, tensor<f32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// The complex of a value's real and imaginary parts, each behind the same
// broadcast_in_dim, as Reactant writes a laid-out complex field: read
// through, so the term reads the field and no transpose is left.
// CHECK-LABEL: func.func @read_through_parts_laid_out
// CHECK-SAME: (%[[X:.*]]: tensor<8x16xcomplex<f32>>)
// CHECK-NOT: stablehlo.real
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[S:.*]] = distributed.Term "scan"(%[[X]]) roles <([i, j])->([i, j]) {i=8, j=16}>
// CHECK-NOT: stablehlo.transpose
// CHECK: return %[[S]]
func.func @read_through_parts_laid_out(%x: tensor<8x16xcomplex<f32>>) -> tensor<8x16xcomplex<f32>> {
  %re = stablehlo.real %x : (tensor<8x16xcomplex<f32>>) -> tensor<8x16xf32>
  %im = stablehlo.imag %x : (tensor<8x16xcomplex<f32>>) -> tensor<8x16xf32>
  %tre = stablehlo.broadcast_in_dim %re, dims = [1, 0] : (tensor<8x16xf32>) -> tensor<16x8xf32>
  %tim = stablehlo.broadcast_in_dim %im, dims = [1, 0] : (tensor<8x16xf32>) -> tensor<16x8xf32>
  %c = stablehlo.complex %tre, %tim : tensor<16x8xcomplex<f32>>
  %init = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  %0 = "stablehlo.reduce_window"(%c, %init) <{padding = dense<[[0, 0], [7, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 8>}> ({
  ^bb0(%a: tensor<complex<f32>>, %b: tensor<complex<f32>>):
    %s = stablehlo.add %a, %b : tensor<complex<f32>>
    stablehlo.return %s : tensor<complex<f32>>
  }) : (tensor<16x8xcomplex<f32>>, tensor<complex<f32>>) -> tensor<16x8xcomplex<f32>>
  %r = stablehlo.transpose %0, dims = [1, 0] : (tensor<16x8xcomplex<f32>>) -> tensor<8x16xcomplex<f32>>
  return %r : tensor<8x16xcomplex<f32>>
}

// -----

// Parts laid out by different transposes are not one value laid out: the
// complex is not read through.
// CHECK-LABEL: func.func @no_read_through_parts_apart
// CHECK: %[[C:.*]] = stablehlo.complex
// CHECK: distributed.Term "scan"(%[[C]])
func.func @no_read_through_parts_apart(%x: tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>> {
  %re = stablehlo.real %x : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xf32>
  %im = stablehlo.imag %x : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xf32>
  %tre = stablehlo.transpose %re, dims = [1, 0] : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %c = stablehlo.complex %tre, %im : tensor<8x8xcomplex<f32>>
  %init = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  %0 = "stablehlo.reduce_window"(%c, %init) <{padding = dense<[[7, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 8, 1>}> ({
  ^bb0(%a: tensor<complex<f32>>, %b: tensor<complex<f32>>):
    %s = stablehlo.add %a, %b : tensor<complex<f32>>
    stablehlo.return %s : tensor<complex<f32>>
  }) : (tensor<8x8xcomplex<f32>>, tensor<complex<f32>>) -> tensor<8x8xcomplex<f32>>
  return %0 : tensor<8x8xcomplex<f32>>
}
