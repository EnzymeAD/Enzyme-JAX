// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term %s | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | count 0
// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=check-parts %s -o /dev/null 2>&1 | count 0
// RUN: not enzymexlamlir-opt --verify-each "--distributed-lower-grammar-term=check-parts mutate=part" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART
// RUN: not enzymexlamlir-opt --verify-each "--distributed-lower-grammar-term=check-parts mutate=drop-part" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DROP
// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=mutate=lowering %s | FileCheck %s --check-prefix=MUTATED

// A relayout whose input and output layouts are the same moves nothing: its
// lowering emits no collective and returns its input, and it has no parts to
// report (print-parts is silent). With no parts to alter or drop, the part
// mutations have nothing to act on and say so.

// PART: error: mutate=part found no part to alter
// DROP: error: mutate=drop-part found no part to drop
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<2x8xf32>) -> tensor<2x8xf32>
// CHECK-NOT: distributed.Collective
// CHECK: return %[[ARG]]
// MUTATED-LABEL: func.func private @main_per_device(
// MUTATED-SAME: %[[ARG:.*]]: tensor<2x8xf32>)
// MUTATED: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<2x8xf32>
// MUTATED-NEXT: stablehlo.add %[[ARG]], %[[ONE]]
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @identity(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %f0 = axis.factor %a0 : !distributed.logical_mesh_axis<4><4, 1>
  %p0 = axis.product(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %a1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %f1 = axis.factor %a1 : !distributed.logical_mesh_axis<8><8, 1>
  %p1 = axis.product(%f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %b0 = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  %g0 = axis.factor %b0 : !distributed.logical_mesh_axis<4><4, 1>
  %q0 = axis.product(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %b1 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %g1 = axis.factor %b1 : !distributed.logical_mesh_axis<8><8, 1>
  %q1 = axis.product(%g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %x = distributed.Tensor axes(%f0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %f1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "relayout"(%x) axes(%p0 : !axis.factor_group<4>, %p1 : !axis.factor_group<8>, %q0 : !axis.factor_group<4>, %q1 : !axis.factor_group<8>) roles <([i, j])->([k, l]) {i=4, j=8, k=4, l=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
