// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-lower-grammar-term %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS

// The tridiagonal base case solves each device's whole systems with
// enzymexla.linalg.tridiagonal_solve, transposing the tiles from the term's
// order (system first) into the op's (diagonals [batch..., m], right-hand
// side [batch..., m, columns]) and the solution back. The solve is one of the
// parts the search prices the term by (PARTS).

// A batch held on both mesh digits: each device solves one 8-row system.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%[[B:.*]]: tensor<8x1xf32>, %[[DL:.*]]: tensor<8x1xf32>, %[[D:.*]]: tensor<8x1xf32>, %[[DU:.*]]: tensor<8x1xf32>) -> tensor<8x1xf32>
// CHECK-DAG: %[[TB:.*]] = stablehlo.transpose %[[B]], dims = [1, 0] : (tensor<8x1xf32>) -> tensor<1x8xf32>
// CHECK-DAG: %[[RB:.*]] = stablehlo.reshape %[[TB]] : (tensor<1x8xf32>) -> tensor<1x8x1xf32>
// CHECK-DAG: %[[TDL:.*]] = stablehlo.transpose %[[DL]], dims = [1, 0] : (tensor<8x1xf32>) -> tensor<1x8xf32>
// CHECK-DAG: %[[TD:.*]] = stablehlo.transpose %[[D]], dims = [1, 0]
// CHECK-DAG: %[[TDU:.*]] = stablehlo.transpose %[[DU]], dims = [1, 0]
// CHECK: %[[X:.*]], %{{.*}} = enzymexla.linalg.tridiagonal_solve %[[TDL]], %[[TD]], %[[TDU]], %[[RB]] : (tensor<1x8xf32>, tensor<1x8xf32>, tensor<1x8xf32>, tensor<1x8x1xf32>) -> (tensor<1x8x1xf32>, tensor<1xi32>)
// CHECK: %[[RX:.*]] = stablehlo.reshape %[[X]] : (tensor<1x8x1xf32>) -> tensor<1x8xf32>
// CHECK: %[[TX:.*]] = stablehlo.transpose %[[RX]], dims = [1, 0] : (tensor<1x8xf32>) -> tensor<8x1xf32>
// CHECK: return %[[TX]]
// PARTS: part enzymexla.linalg.tridiagonal_solve (tensor<1x8xf32>, tensor<1x8xf32>, tensor<1x8xf32>, tensor<1x8x1xf32>) -> (tensor<1x8x1xf32>, tensor<1xi32>)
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

// Right-hand-side columns, partly held, become the op's one column dimension.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%[[B:.*]]: tensor<8x1x2xcomplex<f32>>, %[[DL:.*]]: tensor<8x1xcomplex<f32>>, %[[D:.*]]: tensor<8x1xcomplex<f32>>, %[[DU:.*]]: tensor<8x1xcomplex<f32>>) -> tensor<8x1x2xcomplex<f32>>
// CHECK-DAG: %[[TB:.*]] = stablehlo.transpose %[[B]], dims = [1, 0, 2] : (tensor<8x1x2xcomplex<f32>>) -> tensor<1x8x2xcomplex<f32>>
// CHECK-DAG: %[[TDL:.*]] = stablehlo.transpose %[[DL]], dims = [1, 0]
// CHECK-DAG: %[[TD:.*]] = stablehlo.transpose %[[D]], dims = [1, 0]
// CHECK-DAG: %[[TDU:.*]] = stablehlo.transpose %[[DU]], dims = [1, 0]
// CHECK: %[[X:.*]], %{{.*}} = enzymexla.linalg.tridiagonal_solve %[[TDL]], %[[TD]], %[[TDU]], %[[TB]] : {{.*}} -> (tensor<1x8x2xcomplex<f32>>, tensor<1xi32>)
// CHECK: %[[TX:.*]] = stablehlo.transpose %[[X]], dims = [1, 0, 2] : (tensor<1x8x2xcomplex<f32>>) -> tensor<8x1x2xcomplex<f32>>
// CHECK: return %[[TX]]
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

// -----

// Two batch dimensions after the system: the system moves last.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%[[B:.*]]: tensor<8x4x2xf32>, %[[DL:.*]]: tensor<8x4x2xf32>, %[[D:.*]]: tensor<8x4x2xf32>, %[[DU:.*]]: tensor<8x4x2xf32>) -> tensor<8x4x2xf32>
// CHECK-DAG: %[[TB:.*]] = stablehlo.transpose %[[B]], dims = [1, 2, 0] : (tensor<8x4x2xf32>) -> tensor<4x2x8xf32>
// CHECK-DAG: %[[RB:.*]] = stablehlo.reshape %[[TB]] : (tensor<4x2x8xf32>) -> tensor<4x2x8x1xf32>
// CHECK-DAG: %[[TDL:.*]] = stablehlo.transpose %[[DL]], dims = [1, 2, 0]
// CHECK: %[[X:.*]], %{{.*}} = enzymexla.linalg.tridiagonal_solve %[[TDL]], %{{.*}}, %{{.*}}, %[[RB]] : {{.*}} -> (tensor<4x2x8x1xf32>, tensor<4x2xi32>)
// CHECK: %[[RX:.*]] = stablehlo.reshape %[[X]] : (tensor<4x2x8x1xf32>) -> tensor<4x2x8xf32>
// CHECK: %[[TX:.*]] = stablehlo.transpose %[[RX]], dims = [2, 0, 1] : (tensor<4x2x8xf32>) -> tensor<8x4x2xf32>
// CHECK: return %[[TX]]
!a8 = !distributed.logical_mesh_axis<8>
!a4 = !distributed.logical_mesh_axis<4>
!a2 = !distributed.logical_mesh_axis<2>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @tridiagonal_two_batch_dimensions(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 4 : !a4
  %c = distributed.LogicalMeshAxes 2 : !a2
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %cf = axis.factor %c : !distributed.logical_mesh_axis<2><2, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f4)
  %ci = axis.product(%cf : !f2)
  %rhs = distributed.Tensor axes(%af : !f8, %bf : !f4, %cf : !f2) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "tridiagonal"(%rhs, %rhs, %rhs, %rhs) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<4>, %ci : !axis.factor_group<2>) roles <([i, j, k], [i, j, k], [i, j, k], [i, j, k])->([i, j, k]) {i=8, j=4, k=2}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 4>, array<i64: 2>], layout = [array<i64>, array<i64>]},
                {dims = [array<i64: 8>, array<i64: 4>, array<i64: 2>], layout = [array<i64>, array<i64>]},
                {dims = [array<i64: 8>, array<i64: 4>, array<i64: 2>], layout = [array<i64>, array<i64>]},
                {dims = [array<i64: 8>, array<i64: 4>, array<i64: 2>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 4>, array<i64: 2>], layout = [array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4, %cf : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A single system is already in the op's order: no transpose.
// CHECK-LABEL: func.func private @main_per_device
// CHECK-SAME: (%[[B:.*]]: tensor<8xf32>, %[[DL:.*]]: tensor<8xf32>, %[[D:.*]]: tensor<8xf32>, %[[DU:.*]]: tensor<8xf32>) -> tensor<8xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[RB:.*]] = stablehlo.reshape %[[B]] : (tensor<8xf32>) -> tensor<8x1xf32>
// CHECK: %[[X:.*]], %{{.*}} = enzymexla.linalg.tridiagonal_solve %[[DL]], %[[D]], %[[DU]], %[[RB]] : (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>, tensor<8x1xf32>) -> (tensor<8x1xf32>, tensor<i32>)
// CHECK: %[[RX:.*]] = stablehlo.reshape %[[X]] : (tensor<8x1xf32>) -> tensor<8xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK: return %[[RX]]
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @tridiagonal_single_system_no_transpose(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %ai = axis.product(%af : !f8)
  %rhs = distributed.Tensor axes(%af : !f8) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "tridiagonal"(%rhs, %rhs, %rhs, %rhs) axes(%ai : !axis.factor_group<8>) roles <([i], [i], [i], [i])->([i]) {i=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 8>], layout = [array<i64>, array<i64>]},
                {dims = [array<i64: 8>], layout = [array<i64>, array<i64>]},
                {dims = [array<i64: 8>], layout = [array<i64>, array<i64>]},
                {dims = [array<i64: 8>], layout = [array<i64>, array<i64>]}],
      outputs = [{dims = [array<i64: 8>], layout = [array<i64>, array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
