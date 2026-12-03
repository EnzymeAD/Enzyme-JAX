// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term %s | FileCheck %s

// distributed-lower-grammar-term lowers one chunk j of k of a term carrying
// distributed.term_chunk on a copy of its mesh with a chunk axis appended: the
// real axes' id strides are multiplied by k and the chunk axis, of id stride
// 1, holds the chunk digit. The per-device program reads the partition id
// id*k + j, so it decodes the device's own coordinates and the chunk
// coordinate j; @main takes and returns chunk j's tensors.
//
// Every case is on a mesh of 2 x 2 devices (id strides 2 and 1) or of 2
// devices, with chunks of 2, so the chunk mesh's id strides are 4, 2, 1 or
// 2, 1. Each case checks the local types; those that read the device's
// position check what the chunk coordinate reaches.

// A dft's batch digit, local, as the chunk digit (chunk 1 of 2): the local
// tile loses the digit, the partition id is id*2 + 1, and the held batch
// digit's coordinate on axis 0 is decoded at id stride 2*2.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %{{.*}}: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
// CHECK-NEXT: %[[ID:.*]] = stablehlo.partition_id
// CHECK-NEXT: %[[K:.*]] = stablehlo.constant dense<2> : tensor<ui32>
// CHECK-NEXT: %[[SCALED:.*]] = stablehlo.multiply %[[ID]], %[[K]]
// CHECK-NEXT: %[[J:.*]] = stablehlo.constant dense<1> : tensor<ui32>
// CHECK-NEXT: %[[CHUNKED:.*]] = stablehlo.add %[[SCALED]], %[[J]]
// CHECK-NEXT: %[[DEVICE:.*]] = stablehlo.convert %[[CHUNKED]]
// CHECK-NEXT: %[[STRIDE:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: stablehlo.divide %[[DEVICE]], %[[STRIDE]]
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [8] : (tensor<8xcomplex<f32>>)
// CHECK-LABEL: func.func @main(
// CHECK-SAME: tensor<2x8xcomplex<f32>>
// CHECK-SAME: -> (tensor<2x8xcomplex<f32>>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @dft_batch(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %ak = distributed.LogicalMeshAxes 8 : !a8
  %fk = axis.factor %ak : !distributed.logical_mesh_axis<8><8, 1>
  %pk = axis.product(%fk : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "dft"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>, %pk : !axis.factor_group<8>) roles <([i, j])->([i, k]) {i=4, j=8, k=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]},
      distributed.term_chunk = {extents = array<i64: 2>, index = 1, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fk : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A twiddle's dimension 0 chunked along its minor digit, local (chunk 1 of
// 2): the global index along dimension 0 is the held digit's coordinate
// times 2 plus the chunk coordinate, which the chunk axis decodes at id
// stride 1.
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %{{.*}}: tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
// CHECK: %[[DEVICE:.*]] = stablehlo.convert
// CHECK-NEXT: %[[STRIDE0:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: %[[EXTENT0:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[QUOTIENT0:.*]] = stablehlo.divide %[[DEVICE]], %[[STRIDE0]]
// CHECK-NEXT: %[[HELD:.*]] = stablehlo.remainder %[[QUOTIENT0]], %[[EXTENT0]]
// CHECK: %[[STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[EXTENT2:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[QUOTIENT2:.*]] = stablehlo.divide %[[DEVICE]], %[[STRIDE2]]
// CHECK-NEXT: %[[CHUNK:.*]] = stablehlo.remainder %[[QUOTIENT2]], %[[EXTENT2]]
// CHECK: %[[HELD_STRIDE:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[HELD]], %[[HELD_STRIDE]]
// CHECK: %[[CHUNK_STRIDE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[CHUNK]], %[[CHUNK_STRIDE]]
// CHECK: stablehlo.cosine %{{.*}} : tensor<1x8xf32>
// CHECK-LABEL: func.func @main(
// CHECK-SAME: tensor<2x8xcomplex<f32>>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @twiddle_dimension_offset(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %ai = distributed.LogicalMeshAxes 4 : !a4
  %fi = axis.factor %ai : !distributed.logical_mesh_axis<4><4, 1>
  %pi = axis.product(%fi : !f4)
  %aj = distributed.LogicalMeshAxes 8 : !a8
  %fj = axis.factor %aj : !distributed.logical_mesh_axis<8><8, 1>
  %pj = axis.product(%fj : !f8)
  %x = distributed.Tensor axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%pi : !axis.factor_group<4>, %pj : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=4, j=8}> {distributed.term_assignment = {
      mesh = @physical_mesh,
      digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>]}]},
      distributed.term_chunk = {extents = array<i64: 2>, index = 1, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fi : !f4, %fj : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A held srt_swap chunked along its batch digit (chunk 0 of 2): its
// all-gather names the chunk axis as a digit that stays put, so the chunk mesh
// takes the mesh's place in the output.
// CHECK: distributed.PhysicalMesh @physical_mesh {{.*}} axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {distributed.chunk_axis}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x2xf32>) -> tensor<1x2xf32>
// CHECK: distributed.Collective %[[ARG]] : tensor<1x2xf32> on %{{.*}} : <4> to tensor<1x2x2xf32>
// CHECK-LABEL: func.func @main(
// CHECK-SAME: tensor<2x2xf32>
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @srt_swap_held_batch(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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

// -----

// A relayout between two layouts that both keep dimension 0's minor digit
// local, chunked along it (chunk 1 of 2): its collective moves the two held
// digits and leaves the chunk axis alone.
// CHECK: distributed.PhysicalMesh @physical_mesh {{.*}} axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {distributed.chunk_axis}
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x4xf32>) -> tensor<1x4xf32>
// CHECK: distributed.Collective %[[ARG]] : tensor<1x4xf32> on %{{.*}} : <8> to tensor<1x4xf32> on %{{.*}} : <8>
// CHECK-LABEL: func.func @main(
// CHECK-SAME: tensor<2x8xf32>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @relayout_carried_digit(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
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
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 4>], layout = [array<i64: 1, 0>, array<i64: 0, 0>]}]},
      distributed.term_chunk = {extents = array<i64: 2>, index = 1, inputs = [array<i64: 0, 1>], outputs = [array<i64: 0, 1>]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%g0 : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>, %g1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
