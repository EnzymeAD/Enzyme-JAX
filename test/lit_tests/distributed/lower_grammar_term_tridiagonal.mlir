// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-lower-grammar-term %s | FileCheck %s

// The tridiagonal base case solves whole systems on each device's tiles: the
// Thomas sweep as a forward and a backward while loop along the system's
// local dimension 0, each step slicing one row. Each loop carries the row it
// last wrote as a separate value and never slices a tensor it updates.

// A batch dimension held on both mesh digits: each device solves 8-row
// systems on 8x1 tiles. The diagonals have the right-hand side's tile, so
// nothing is broadcast.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%[[B:.*]]: tensor<8x1xf32>, %[[DL:.*]]: tensor<8x1xf32>, %[[D:.*]]: tensor<8x1xf32>, %[[DU:.*]]: tensor<8x1xf32>) -> tensor<8x1xf32>
// CHECK-NOT: broadcast_in_dim
// The forward body at row r, carrying c[r-1] and y[r-1] as rows:
// w = d[r] - dl[r] c[r-1], c[r] = du[r] / w and y[r] = (b[r] - dl[r] y[r-1]) / w.
// The carried rows start at row 0: c[0] = du[0] / d[0], y[0] = b[0] / d[0].
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[D0:.*]] = stablehlo.dynamic_slice %[[D]], %[[ZERO]], %[[ZERO]]
// CHECK-DAG: %[[DU0:.*]] = stablehlo.dynamic_slice %[[DU]], %[[ZERO]], %[[ZERO]]
// CHECK-DAG: %[[B0:.*]] = stablehlo.dynamic_slice %[[B]], %[[ZERO]], %[[ZERO]]
// CHECK-DAG: %[[C0:.*]] = stablehlo.divide %[[DU0]], %[[D0]]
// CHECK-DAG: %[[Y0:.*]] = stablehlo.divide %[[B0]], %[[D0]]
// CHECK: %[[FORWARD:.*]]:5 = stablehlo.while(%[[R:[^ ]+]] = %{{[^ ]+}}, %[[CP:[^ ]+]] = %[[C0]], %[[YP:[^ ]+]] = %[[Y0]], %[[CS:[^ ]+]] = %{{[^ ]+}}, %[[YS:[^ ]+]] = %{{[^ ]+}}) : tensor<i64>, tensor<1x1xf32>, tensor<1x1xf32>, tensor<8x1xf32>, tensor<8x1xf32>
// CHECK: } do {
// CHECK-DAG: %[[DLR:.*]] = stablehlo.dynamic_slice %[[DL]], %[[R]], {{.*}} sizes = [1, 1] : (tensor<8x1xf32>, tensor<i64>, tensor<i64>) -> tensor<1x1xf32>
// CHECK-DAG: %[[DR:.*]] = stablehlo.dynamic_slice %[[D]], %[[R]],
// CHECK-DAG: %[[DUR:.*]] = stablehlo.dynamic_slice %[[DU]], %[[R]],
// CHECK-DAG: %[[BR:.*]] = stablehlo.dynamic_slice %[[B]], %[[R]],
// CHECK-NOT: stablehlo.dynamic_slice %[[CS]]
// CHECK-NOT: stablehlo.dynamic_slice %[[YS]]
// CHECK: %[[LC:.*]] = stablehlo.multiply %[[DLR]], %[[CP]]
// CHECK: %[[W:.*]] = stablehlo.subtract %[[DR]], %[[LC]]
// CHECK: %[[C:.*]] = stablehlo.divide %[[DUR]], %[[W]]
// CHECK: %[[LY:.*]] = stablehlo.multiply %[[DLR]], %[[YP]]
// CHECK: %[[BLY:.*]] = stablehlo.subtract %[[BR]], %[[LY]]
// CHECK: %[[Y:.*]] = stablehlo.divide %[[BLY]], %[[W]]
// CHECK-DAG: %[[CN:.*]] = stablehlo.dynamic_update_slice %[[CS]], %[[C]], %[[R]],
// CHECK-DAG: %[[YN:.*]] = stablehlo.dynamic_update_slice %[[YS]], %[[Y]], %[[R]],
// CHECK: stablehlo.return %{{[^ ]+}}, %[[C]], %[[Y]], %[[CN]], %[[YN]] :
// The backward body at row k = n - 1 - s, carrying x[k+1] as a row from
// x[n-1] = y[n-1]: x[k] = y[k] - c[k] x[k+1].
// CHECK: %[[BACKWARD:.*]]:3 = stablehlo.while(%[[S:[^ ]+]] = %{{[^ ]+}}, %[[XN:[^ ]+]] = %[[FORWARD]]#2, %[[XS:[^ ]+]] = %[[FORWARD]]#4)
// CHECK: } do {
// CHECK: %[[K:.*]] = stablehlo.subtract %{{.*}}, %[[S]] : tensor<i64>
// CHECK-DAG: %[[YK:.*]] = stablehlo.dynamic_slice %[[FORWARD]]#4, %[[K]],
// CHECK-DAG: %[[CK:.*]] = stablehlo.dynamic_slice %[[FORWARD]]#3, %[[K]],
// CHECK-NOT: stablehlo.dynamic_slice %[[XS]]
// CHECK: %[[CX:.*]] = stablehlo.multiply %[[CK]], %[[XN]]
// CHECK: %[[X:.*]] = stablehlo.subtract %[[YK]], %[[CX]]
// CHECK: %[[XU:.*]] = stablehlo.dynamic_update_slice %[[XS]], %[[X]], %[[K]],
// CHECK: stablehlo.return %{{[^ ]+}}, %[[X]], %[[XU]] :
// CHECK: return %[[BACKWARD]]#2 : tensor<8x1xf32>
!a8 = !distributed.logical_mesh_axis<8>
!a4 = !distributed.logical_mesh_axis<4>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @tridiagonal_batch_held(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f4)
  %rhs = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  %dl = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  %d = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  %du = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "tridiagonal"(%rhs, %dl, %d, %du) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<4>) roles <([i, j], [i, j], [i, j], [i, j])->([i, j]) {i=8, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64: 1, 1>]},
                {dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64: 1, 1>]},
                {dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64: 1, 1>]},
                {dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64: 1, 1>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64: 1, 1>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// Four right-hand-side columns, along a dimension the diagonals don't carry:
// mesh digit 0 holds the batch dimension and mesh digit 1 the columns' major
// digit, over which the diagonals are replicated. The diagonals are broadcast
// over the columns of the right-hand side's 8x1x2 tile before the sweep.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%[[B:.*]]: tensor<8x1x2xcomplex<f32>>, %[[DL:.*]]: tensor<8x1xcomplex<f32>>, %[[D:.*]]: tensor<8x1xcomplex<f32>>, %[[DU:.*]]: tensor<8x1xcomplex<f32>>) -> tensor<8x1x2xcomplex<f32>>
// CHECK: stablehlo.broadcast_in_dim %[[DL]], dims = [0, 1] : (tensor<8x1xcomplex<f32>>) -> tensor<8x1x2xcomplex<f32>>
// CHECK: stablehlo.broadcast_in_dim %[[D]], dims = [0, 1]
// CHECK: stablehlo.broadcast_in_dim %[[DU]], dims = [0, 1]
// CHECK: stablehlo.while
// CHECK: stablehlo.dynamic_slice {{.*}} sizes = [1, 1, 2]
// CHECK: stablehlo.while
!a8 = !distributed.logical_mesh_axis<8>
!a2 = !distributed.logical_mesh_axis<2>
!a4 = !distributed.logical_mesh_axis<4>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f2 = !axis.axis_factor<!a2, 2, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @tridiagonal_columns(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 2 : !a2
  %c = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %cf = axis.factor %c : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f2)
  %ci = axis.product(%cf : !f4)
  %rhs = distributed.Tensor axes(%af : !f8, %bf : !f2, %cf : !f4) : !distributed.tensor<complex<f32>>
  %dl = distributed.Tensor axes(%af : !f8, %bf : !f2) : !distributed.tensor<complex<f32>>
  %d = distributed.Tensor axes(%af : !f8, %bf : !f2) : !distributed.tensor<complex<f32>>
  %du = distributed.Tensor axes(%af : !f8, %bf : !f2) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "tridiagonal"(%rhs, %dl, %d, %du) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<2>, %ci : !axis.factor_group<4>) roles <([i, j, k], [i, j], [i, j], [i, j])->([i, j, k]) {i=8, j=2, k=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64: 2, 0>]},
                {dims = [array<i64: 8>, array<i64: 2>], layout = [array<i64: 1, 0>, array<i64>]},
                {dims = [array<i64: 8>, array<i64: 2>], layout = [array<i64: 1, 0>, array<i64>]},
                {dims = [array<i64: 8>, array<i64: 2>], layout = [array<i64: 1, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 1, 0>, array<i64: 2, 0>]}]}}
      : (!distributed.tensor<complex<f32>>, !distributed.tensor<complex<f32>>, !distributed.tensor<complex<f32>>, !distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f2, %cf : !f4) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}
