// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-lower-grammar-term=mutate=lowering %s | FileCheck %s

// mutate=lowering adds one to every output of the lowering, in the output's own
// element type.

// CHECK-LABEL: func.func private @main_per_device
// CHECK: %[[NEGATED:.*]] = stablehlo.negate %arg0 : tensor<2xi32>
// CHECK-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<2xi32>
// CHECK-NEXT: stablehlo.add %[[NEGATED]], %[[ONE]] : tensor<2xi32>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @mutate_integer(%arg: !distributed.tensor<i32>) -> !distributed.tensor<i32> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<i32>
  %t = distributed.GrammarTerm "test_negate"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}]}} : (!distributed.tensor<i32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<i32>
  return %y : !distributed.tensor<i32>
}

// -----

// CHECK-LABEL: func.func private @main_per_device
// CHECK: %[[NEGATED:.*]] = stablehlo.negate %arg0 : tensor<2xcomplex<f32>>
// CHECK-NEXT: %[[ONE:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<2xcomplex<f32>>
// CHECK-NEXT: stablehlo.add %[[NEGATED]], %[[ONE]] : tensor<2xcomplex<f32>>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @mutate_complex(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 4 : !a4
  %f = axis.factor %a : !distributed.logical_mesh_axis<4><4, 1>
  %p = axis.product(%f : !f4)
  %x = distributed.Tensor axes(%f : !f4) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "test_negate"(%x) axes(%p : !axis.factor_group<4>) roles <([i])->([i]) {i=4}> {distributed.term_assignment = {mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>], inputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}], outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}]}} : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f4) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}
