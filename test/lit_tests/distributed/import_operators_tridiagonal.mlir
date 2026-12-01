// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-import-operators %s | FileCheck %s

// distributed-import-operators reads enzymexla.linalg.tridiagonal_solve as a
// tridiagonal term: the right-hand side B first, then the lower, main and
// upper diagonals, with the system dimension first and batch after. B's
// columns are a batch dimension the diagonals don't carry, dropped when there
// is one column. `info` is dropped when unused and otherwise computed from
// the solution's finiteness.

// Reactant's form: a field laid out (z, y, x) reversed into the op's order
// with a unit column, the diagonals transposed likewise, and the solution
// reversed back. The term reads the field and the diagonals as they are, and
// only a reshape restores the frontend's layout.
// CHECK-LABEL: func.func @reactant_interface
// CHECK-SAME: (%[[F:.*]]: tensor<8x4x2xcomplex<f64>>, %[[L:.*]]: tensor<8x4x2xcomplex<f64>>, %[[M:.*]]: tensor<8x4x2xcomplex<f64>>, %[[U:.*]]: tensor<8x4x2xcomplex<f64>>)
// CHECK-NOT: stablehlo.transpose
// CHECK-NOT: enzymexla.linalg.tridiagonal_solve
// CHECK: %[[X:.*]] = distributed.Term "tridiagonal"(%[[F]], %[[L]], %[[M]], %[[U]]) roles <([i, j, k], [i, j, k], [i, j, k], [i, j, k])->([i, j, k]) {i=8, j=4, k=2}>
// CHECK-NOT: stablehlo.transpose
// CHECK-NOT: stablehlo.is_finite
// CHECK: %[[R:.*]] = stablehlo.reshape %[[X]] : (tensor<8x4x2xcomplex<f64>>) -> tensor<1x8x4x2xcomplex<f64>>
// CHECK: stablehlo.reshape %[[R]] : (tensor<1x8x4x2xcomplex<f64>>) -> tensor<8x4x2xcomplex<f64>>
func.func @reactant_interface(%f: tensor<8x4x2xcomplex<f64>>, %l: tensor<8x4x2xcomplex<f64>>, %m: tensor<8x4x2xcomplex<f64>>, %u: tensor<8x4x2xcomplex<f64>>) -> tensor<8x4x2xcomplex<f64>> {
  %0 = stablehlo.broadcast_in_dim %f, dims = [2, 1, 0] : (tensor<8x4x2xcomplex<f64>>) -> tensor<2x4x8x1xcomplex<f64>>
  %1 = stablehlo.real %0 : (tensor<2x4x8x1xcomplex<f64>>) -> tensor<2x4x8x1xf64>
  %2 = stablehlo.imag %0 : (tensor<2x4x8x1xcomplex<f64>>) -> tensor<2x4x8x1xf64>
  %b = stablehlo.complex %1, %2 : tensor<2x4x8x1xcomplex<f64>>
  %dl = stablehlo.transpose %l, dims = [2, 1, 0] : (tensor<8x4x2xcomplex<f64>>) -> tensor<2x4x8xcomplex<f64>>
  %d = stablehlo.transpose %m, dims = [2, 1, 0] : (tensor<8x4x2xcomplex<f64>>) -> tensor<2x4x8xcomplex<f64>>
  %du = stablehlo.transpose %u, dims = [2, 1, 0] : (tensor<8x4x2xcomplex<f64>>) -> tensor<2x4x8xcomplex<f64>>
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<2x4x8xcomplex<f64>>, tensor<2x4x8xcomplex<f64>>, tensor<2x4x8xcomplex<f64>>, tensor<2x4x8x1xcomplex<f64>>) -> (tensor<2x4x8x1xcomplex<f64>>, tensor<2x4xi32>)
  %3 = stablehlo.transpose %x, dims = [3, 2, 1, 0] : (tensor<2x4x8x1xcomplex<f64>>) -> tensor<1x8x4x2xcomplex<f64>>
  %4 = stablehlo.reshape %3 : (tensor<1x8x4x2xcomplex<f64>>) -> tensor<8x4x2xcomplex<f64>>
  return %4 : tensor<8x4x2xcomplex<f64>>
}

// -----

// Three columns in the op's own layout: the system moves first, the columns
// are the right-hand side's last dimension, which the diagonals lack, and the
// solution moves back.
// CHECK-LABEL: func.func @three_columns
// CHECK-SAME: (%[[DL:.*]]: tensor<4x8xf32>, %[[D:.*]]: tensor<4x8xf32>, %[[DU:.*]]: tensor<4x8xf32>, %[[B:.*]]: tensor<4x8x3xf32>)
// CHECK-DAG: %[[TB:.*]] = stablehlo.transpose %[[B]], dims = [1, 0, 2]
// CHECK-DAG: %[[TDL:.*]] = stablehlo.transpose %[[DL]], dims = [1, 0]
// CHECK-DAG: %[[TD:.*]] = stablehlo.transpose %[[D]], dims = [1, 0]
// CHECK-DAG: %[[TDU:.*]] = stablehlo.transpose %[[DU]], dims = [1, 0]
// CHECK: %[[X:.*]] = distributed.Term "tridiagonal"(%[[TB]], %[[TDL]], %[[TD]], %[[TDU]]) roles <([i, j, k], [i, j], [i, j], [i, j])->([i, j, k]) {i=8, j=4, k=3}>
// CHECK: %[[R:.*]] = stablehlo.transpose %[[X]], dims = [1, 0, 2]
// CHECK: return %[[R]]
func.func @three_columns(%dl: tensor<4x8xf32>, %d: tensor<4x8xf32>, %du: tensor<4x8xf32>, %b: tensor<4x8x3xf32>) -> tensor<4x8x3xf32> {
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8xf32>, tensor<4x8x3xf32>) -> (tensor<4x8x3xf32>, tensor<4xi32>)
  return %x : tensor<4x8x3xf32>
}

// -----

// A used `info` is whether each system's solution is finite, over its rows and
// columns: for complex elements both parts, reduced with an and, negated and
// converted to the result's type.
// CHECK-LABEL: func.func @info_used
// CHECK: %[[X:.*]] = distributed.Term "tridiagonal"
// CHECK-DAG: %[[RE:.*]] = stablehlo.real %[[X]]
// CHECK-DAG: %[[IM:.*]] = stablehlo.imag %[[X]]
// CHECK-DAG: %[[FRE:.*]] = stablehlo.is_finite %[[RE]]
// CHECK-DAG: %[[FIM:.*]] = stablehlo.is_finite %[[IM]]
// CHECK: %[[F:.*]] = stablehlo.and %[[FRE]], %[[FIM]] : tensor<8x4x3xi1>
// CHECK: %[[A:.*]] = stablehlo.reduce(%[[F]] init: %{{.*}}) applies stablehlo.and across dimensions = [0, 2] : (tensor<8x4x3xi1>, tensor<i1>) -> tensor<4xi1>
// CHECK: %[[N:.*]] = stablehlo.not %[[A]] : tensor<4xi1>
// CHECK: %[[I:.*]] = stablehlo.convert %[[N]] : (tensor<4xi1>) -> tensor<4xi64>
// CHECK: return %{{.*}}, %[[I]]
func.func @info_used(%dl: tensor<4x8xcomplex<f32>>, %d: tensor<4x8xcomplex<f32>>, %du: tensor<4x8xcomplex<f32>>, %b: tensor<4x8x3xcomplex<f32>>) -> (tensor<4x8x3xcomplex<f32>>, tensor<4xi64>) {
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>, tensor<4x8x3xcomplex<f32>>) -> (tensor<4x8x3xcomplex<f32>>, tensor<4xi64>)
  return %x, %info : tensor<4x8x3xcomplex<f32>>, tensor<4xi64>
}

// -----

// One unbatched system with one column, and a scalar `info` read by JAX-style
// masking: the column is reshaped away and the status reduces the system.
// CHECK-LABEL: func.func @unbatched_info
// CHECK: %[[B:.*]] = stablehlo.reshape %{{.*}} : (tensor<8x1xf64>) -> tensor<8xf64>
// CHECK: %[[X:.*]] = distributed.Term "tridiagonal"(%[[B]], %{{.*}}, %{{.*}}, %{{.*}}) roles <([i], [i], [i], [i])->([i]) {i=8}>
// CHECK: %[[F:.*]] = stablehlo.is_finite %[[X]] : (tensor<8xf64>) -> tensor<8xi1>
// CHECK: stablehlo.reduce(%[[F]] init: %{{.*}}) applies stablehlo.and across dimensions = [0] : (tensor<8xi1>, tensor<i1>) -> tensor<i1>
// CHECK: stablehlo.convert %{{.*}} : (tensor<i1>) -> tensor<i32>
func.func @unbatched_info(%dl: tensor<8xf64>, %d: tensor<8xf64>, %du: tensor<8xf64>, %b: tensor<8x1xf64>) -> tensor<8x1xf64> {
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<8xf64>, tensor<8xf64>, tensor<8xf64>, tensor<8x1xf64>) -> (tensor<8x1xf64>, tensor<i32>)
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %ok = stablehlo.compare EQ, %info, %zero : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %nan = stablehlo.constant dense<0x7FF8000000000000> : tensor<8x1xf64>
  %okb = stablehlo.broadcast_in_dim %ok, dims = [] : (tensor<i1>) -> tensor<8x1xi1>
  %r = stablehlo.select %okb, %x, %nan : tensor<8x1xi1>, tensor<8x1xf64>
  return %r : tensor<8x1xf64>
}

// -----

// The op in a private callee, as JAX wraps ops, is imported too.
// CHECK-LABEL: func.func private @callee
// CHECK-NOT: enzymexla.linalg.tridiagonal_solve
// CHECK: distributed.Term "tridiagonal"
func.func @caller(%dl: tensor<8xf32>, %d: tensor<8xf32>, %du: tensor<8xf32>, %b: tensor<8x1xf32>) -> tensor<8x1xf32> {
  %0 = func.call @callee(%dl, %d, %du, %b) : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8x1xf32>) -> tensor<8x1xf32>
  return %0 : tensor<8x1xf32>
}
func.func private @callee(%dl: tensor<8xf32>, %d: tensor<8xf32>, %du: tensor<8xf32>, %b: tensor<8x1xf32>) -> tensor<8x1xf32> {
  %x, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8x1xf32>) -> (tensor<8x1xf32>, tensor<i32>)
  return %x : tensor<8x1xf32>
}

// -----

// Equal off-diagonals behind one transpose: both slots read through to its
// operand, and the shared transpose is erased once.
// CHECK-LABEL: func.func @shared_transpose_off_diagonals
// CHECK-SAME: (%{{.*}}: tensor<8x16x1xf32>, %[[A:.*]]: tensor<16x8xf32>, %{{.*}}: tensor<8x16xf32>)
// CHECK-NOT: stablehlo.transpose %[[A]]
// CHECK: distributed.Term "tridiagonal"(%{{.*}}, %[[A]], %{{.*}}, %[[A]])
func.func @shared_transpose_off_diagonals(%b: tensor<8x16x1xf32>, %a: tensor<16x8xf32>, %d: tensor<8x16xf32>) -> tensor<8x16x1xf32> {
  %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<16x8xf32>) -> tensor<8x16xf32>
  %y, %info = enzymexla.linalg.tridiagonal_solve %t, %d, %t, %b : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16x1xf32>) -> (tensor<8x16x1xf32>, tensor<8xi32>)
  return %y : tensor<8x16x1xf32>
}

// -----

// A transpose read by the right-hand side through a broadcast and by the lower
// diagonal directly: both read through to its operand.
// CHECK-LABEL: func.func @shared_transpose_behind_broadcast
// CHECK-SAME: (%[[A:.*]]: tensor<16x8xf32>
// CHECK-NOT: stablehlo.broadcast_in_dim
// CHECK-NOT: stablehlo.transpose %[[A]]
// CHECK: distributed.Term "tridiagonal"(%[[A]], %[[A]], %{{.*}}, %{{.*}})
func.func @shared_transpose_behind_broadcast(%a: tensor<16x8xf32>, %d: tensor<8x16xf32>, %du: tensor<8x16xf32>) -> tensor<8x16x1xf32> {
  %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<16x8xf32>) -> tensor<8x16xf32>
  %b = stablehlo.broadcast_in_dim %t, dims = [0, 1] : (tensor<8x16xf32>) -> tensor<8x16x1xf32>
  %y, %info = enzymexla.linalg.tridiagonal_solve %t, %d, %du, %b : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16x1xf32>) -> (tensor<8x16x1xf32>, tensor<8xi32>)
  return %y : tensor<8x16x1xf32>
}

// -----

// A transpose the lower diagonal reads directly, before the upper diagonal
// reads it through a broadcast: both the broadcast and the transpose are
// erased.
// CHECK-LABEL: func.func @shared_transpose_listed_before_user
// CHECK-SAME: (%{{.*}}: tensor<8x16x1xf32>, %[[A:.*]]: tensor<16x8xf32>, %{{.*}}: tensor<8x16xf32>)
// CHECK-NOT: stablehlo.broadcast_in_dim
// CHECK-NOT: stablehlo.transpose %[[A]]
// CHECK: distributed.Term "tridiagonal"(%{{.*}}, %[[A]], %{{.*}}, %[[A]])
func.func @shared_transpose_listed_before_user(%b: tensor<8x16x1xf32>, %a: tensor<16x8xf32>, %d: tensor<8x16xf32>) -> tensor<8x16x1xf32> {
  %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<16x8xf32>) -> tensor<8x16xf32>
  %u = stablehlo.broadcast_in_dim %t, dims = [0, 1] : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %y, %info = enzymexla.linalg.tridiagonal_solve %t, %d, %u, %b : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16x1xf32>) -> (tensor<8x16x1xf32>, tensor<8xi32>)
  return %y : tensor<8x16x1xf32>
}

// -----

// The complex of a real tensor's parts isn't a layout of that tensor, so the
// right-hand side reads through the broadcast only and keeps the complex.
// CHECK-LABEL: func.func @negative_complex_of_real_parts
// CHECK: %[[C:.*]] = stablehlo.complex
// CHECK: distributed.Term "tridiagonal"(%[[C]],
func.func @negative_complex_of_real_parts(%x: tensor<8x16xf32>, %dl: tensor<16x8xcomplex<f32>>, %d: tensor<16x8xcomplex<f32>>, %du: tensor<16x8xcomplex<f32>>) -> tensor<16x8x1xcomplex<f32>> {
  %r = stablehlo.real %x : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %i = stablehlo.imag %x : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %c = stablehlo.complex %r, %i : tensor<8x16xcomplex<f32>>
  %b = stablehlo.broadcast_in_dim %c, dims = [1, 0] : (tensor<8x16xcomplex<f32>>) -> tensor<16x8x1xcomplex<f32>>
  %y, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<16x8xcomplex<f32>>, tensor<16x8xcomplex<f32>>, tensor<16x8xcomplex<f32>>, tensor<16x8x1xcomplex<f32>>) -> (tensor<16x8x1xcomplex<f32>>, tensor<16xi32>)
  return %y : tensor<16x8x1xcomplex<f32>>
}
