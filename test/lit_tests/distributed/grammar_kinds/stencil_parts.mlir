// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s

// A stencil's parts: per dimension with held digits, an all-gather of the
// halo slabs over the holding mesh digits and their concatenation, then one
// convolution per step, padded along local dimensions and valid along held
// ones, whose halos each step consumes.

// A local tile: two padded convolutions, no collective.
// CHECK-NOT: part collective
// CHECK: part stablehlo.convolution (tensor<1x16x1xf32>, tensor<3x1x1xf32>) -> (tensor<1x16x1xf32>) {{.*}}padding = dense<1>
// CHECK-NEXT: part stablehlo.convolution (tensor<1x16x1xf32>, tensor<3x1x1xf32>) -> (tensor<1x16x1xf32>)
// CHECK-NEXT: part stablehlo.reshape (tensor<1x16x1xf32>) -> (tensor<16xf32>)
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_local(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// The top digit held: each device's tile of 8 is one chunk. Its halos, 2 per
// side (radius 1 times 2 steps), are gathered over the pair (4 elements of 4
// bytes), concatenated to 12, and the two valid convolutions consume them.
// CHECK: part collective, element bytes 4
// CHECK-NEXT: mesh0.0: extent 2 stride 1 in tile(out0.0) out replicate => all-gather
// CHECK: payload bytes: 16
// CHECK: part stablehlo.concatenate (tensor<1x2x1xf32>, tensor<1x8x1xf32>, tensor<1x2x1xf32>) -> (tensor<1x12x1xf32>)
// CHECK-NEXT: part stablehlo.convolution (tensor<1x12x1xf32>, tensor<3x1x1xf32>) -> (tensor<1x10x1xf32>) {{.*}}padding = dense<0>
// CHECK-NEXT: part stablehlo.convolution (tensor<1x10x1xf32>, tensor<3x1x1xf32>) -> (tensor<1x8x1xf32>)
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_held_top(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "stencil"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {radius = 1, steps = 2} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 8>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 8>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// A convolution takes complex elements, so a complex stencil has the same
// parts at its element type.
// CHECK: part stablehlo.convolution (tensor<1x16x1xcomplex<f32>>, tensor<3x1x1xcomplex<f32>>) -> (tensor<1x16x1xcomplex<f32>>)
!a16 = !distributed.logical_mesh_axis<16>
!f16 = !axis.axis_factor<!a16, 16, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_complex(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 16 : !a16
  %f = axis.factor %a : !distributed.logical_mesh_axis<16><16, 1>
  %p = axis.product(%f : !f16)
  %x = distributed.Tensor axes(%f : !f16) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "stencil"(%x) axes(%p : !axis.factor_group<16>) roles <([i])->([i]) {i=16}> params {radius = 1, steps = 1} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 16>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 16>], layout = [array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f16) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}
