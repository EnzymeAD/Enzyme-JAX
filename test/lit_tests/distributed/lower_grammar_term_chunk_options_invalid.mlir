// RUN: not enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS
// RUN: not enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=check-parts %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS
// RUN: not enzymexlamlir-opt --verify-each --distributed-lower-grammar-term=lower-collectives %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COLLECTIVES

// distributed-lower-grammar-term doesn't read a chunk's parts, which the
// kinds read on the mesh the assignment names, nor lower a chunk's
// collectives, which name the chunk axis. A held srt_swap's chunk has both.
// PARTS: error: print-parts and check-parts don't read a chunk's parts
// COLLECTIVES: error: lowering a chunk's collectives is not implemented: they name the chunk axis
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_chunk_parts_and_collectives_srt_swap(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 2 : !a2
  %f = axis.factor %a : !distributed.logical_mesh_axis<2><2, 1>
  %p = axis.product(%f : !f2)
  %c = distributed.LogicalMeshAxes 4 : !a4
  %fc = axis.factor %c : !distributed.logical_mesh_axis<4><4, 1>
  %pc = axis.product(%fc : !f4)
  %x = distributed.Tensor axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "srt_swap"(%x) axes(%p : !axis.factor_group<2>, %pc : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=2, j=4}> params {descending = true} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2>, array<i64: 2, 2>], layout = [array<i64: 0, 0>]}]},
      distributed.term_chunk = {extents = array<i64: 2>, index = 0, inputs = [array<i64: 1, 0>], outputs = [array<i64: 1, 0>]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f2, %fc : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
