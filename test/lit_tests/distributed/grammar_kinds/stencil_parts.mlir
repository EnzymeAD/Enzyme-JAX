// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s

// A stencil's parts, read off its lowering: per dimension with held digits,
// an exchange of the blocks' halo slabs over the holding mesh digits and the
// halos' concatenation, then one convolution with the kernel per step, padded
// along local dimensions and valid along held ones, whose halos each step
// consumes. Between steps, the halo elements past the tensor's ends are
// zeroed. stencil_lowering.mlir checks the lowering itself.

// A local tile: two padded convolutions, no collective.
// CHECK-NOT: part collective
// CHECK: part stablehlo.convolution (tensor<1x16x1xf32>, tensor<3x1x1xf32>) -> (tensor<1x16x1xf32>) {{.*}}padding = dense<1>
// CHECK-NEXT: part stablehlo.convolution (tensor<1x16x1xf32>, tensor<3x1x1xf32>) -> (tensor<1x16x1xf32>)
// CHECK-NEXT: part stablehlo.reshape (tensor<1x16x1xf32>) -> (tensor<16xf32>)
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The top digit held: each device's tile of 8 is one block. Its halos, 2 per
// side (radius 1 times 2 steps), come from the other device of the pair in
// one permute carrying both sides' slabs (4 elements of 4 bytes), are
// concatenated to 12, and the two valid convolutions consume them. Between
// them the outer halo element on each side is zeroed in place where it lies
// past the tensor's ends.
// CHECK-NOT: part collective
// CHECK: part communication stablehlo.collective_permute (tensor<2x2x1xf32>) -> (tensor<2x2x1xf32>) permute over (0, 1, 2) share 1.000000e+00, bytes 16 -> 16
// CHECK-NOT: part collective
// CHECK: part stablehlo.concatenate (tensor<1x2xf32>, tensor<1x8xf32>, tensor<1x2xf32>) -> (tensor<1x12xf32>)
// CHECK: part stablehlo.convolution (tensor<1x12x1xf32>, tensor<3x1x1xf32>) -> (tensor<1x10x1xf32>) {{.*}}padding = dense<0>
// CHECK: part stablehlo.select (tensor<i1>, tensor<1x1xf32>, tensor<1x1xf32>) -> (tensor<1x1xf32>)
// CHECK: part stablehlo.dynamic_update_slice (tensor<1x10xf32>, tensor<1x1xf32>, tensor<i64>, tensor<i64>) -> (tensor<1x10xf32>)
// CHECK: part stablehlo.select (tensor<i1>, tensor<1x1xf32>, tensor<1x1xf32>) -> (tensor<1x1xf32>)
// CHECK: part stablehlo.dynamic_update_slice (tensor<1x10xf32>, tensor<1x1xf32>, tensor<i64>, tensor<i64>) -> (tensor<1x10xf32>)
// CHECK-NOT: xi1>
// CHECK: part stablehlo.convolution (tensor<1x10x1xf32>, tensor<3x1x1xf32>) -> (tensor<1x8x1xf32>)
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_held_top(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 8>], layout = [array<i64: 0, 0>]},
                {dims = [array<i64: 3>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 2, 8>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A convolution takes complex elements, so a complex stencil has the same
// parts at its element type.
// CHECK: part stablehlo.convolution (tensor<1x16x1xcomplex<f32>>, tensor<3x1x1xcomplex<f32>>) -> (tensor<1x16x1xcomplex<f32>>)
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
!a3 = !distributed.logical_mesh_axis<3>
!f3 = !axis.axis_factor<!a3, 3, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_complex(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %k = distributed.LogicalMeshAxes 3 : !a3
  %fk = axis.factor %k : !distributed.logical_mesh_axis<3><3, 1>
  %pk = axis.product(%fk : !f3)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<complex<f32>>
  %kernel = distributed.Tensor axes(%fk : !f3) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "stencil"(%x, %kernel) axes(%p : !axis.factor_group<16>, %pk : !axis.factor_group<3>) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>]},
                {dims = [array<i64: 3>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>, !distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}
