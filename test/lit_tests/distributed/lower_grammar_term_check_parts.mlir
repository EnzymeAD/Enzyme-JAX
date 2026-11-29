// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=check-parts %s | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=mutate=lowering %s | FileCheck %s --check-prefix=MUTATED
// RUN: not enzymexlamlir-opt --verify-each --distributed-lower-grammar-term="check-parts mutate=part" %s 2>&1 | FileCheck %s --check-prefix=PART
// RUN: not enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=mutate=part %s 2>&1 | FileCheck %s --check-prefix=NEEDS
// RUN: not enzymexlamlir-opt --distributed-lower-grammar-term=mutate=bogus %s 2>&1 | FileCheck %s --check-prefix=BOGUS

// check-parts compares the kind's parts with what its lowering emits, and passes
// when they agree. test_negate's parts are written by hand: one negate kernel on
// the local tile. The mutations break one thing on purpose: `lowering` adds one
// to every lowered output; `part` alters a kernel of the reported parts, so
// that the check reports the difference.

// CHECK-LABEL: module
// CHECK: func.func private @main_per_device
// MUTATED: %[[NEGATED:.*]] = stablehlo.negate %arg0 : tensor<4x2xf32>
// MUTATED-NEXT: %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<4x2xf32>
// MUTATED-NEXT: stablehlo.add %[[NEGATED]], %[[ONE]]
// PART: error: part 0 differs from the lowering: kernel stablehlo.negate with different shapes
// NEEDS: error: mutate=part needs check-parts
// BOGUS: error: mutate must be `lowering`, `part`, `drop-part` or `communication-ids`, found `bogus`
!a8 = !distributed.logical_mesh_axis<8>
!a4 = !distributed.logical_mesh_axis<4>
!f8 = !axis.axis_factor<!a8, 8, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @term(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f4)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "test_negate"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=8, j=4}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 4>, array<i64: 2, 2>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
