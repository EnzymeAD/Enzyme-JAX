// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-lower-grammar-term=print-parts %s -o /dev/null 2>&1 | FileCheck %s

// print-parts prints the scan family's parts, read off its lowering
// (scan_lowering.mlir checks the lowering itself). A scan moves its scanned
// digits last and reduces each row with a reduce_window whose window covers
// each element's prefix; an exclusive scan shifts the result by one with a pad,
// and an affine scan reduces its a and b halves together. A scan_total slices
// each row's last element, and a scan_combine broadcasts the totals over the
// blocks.

// An exclusive add scan of 8, batched over 4: the batch goes first, the
// reduce_window's window spans the 8 with 7 elements of low padding, and a
// pad of the identity 0 shifts the inclusive result one place up.
// CHECK-LABEL: part stablehlo.transpose (tensor<8x4xf32>) -> (tensor<4x8xf32>)
// CHECK-NEXT: part stablehlo.constant () -> (tensor<f32>) {value = dense<0.000000e+00> : tensor<f32>}
// CHECK-NEXT: part stablehlo.reduce_window (tensor<4x8xf32>, tensor<f32>) -> (tensor<4x8xf32>) {padding = dense<{{\[\[}}0, 0], [7, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 8>}
// CHECK-NEXT: part stablehlo.constant () -> (tensor<f32>) {value = dense<0.000000e+00> : tensor<f32>}
// CHECK-NEXT: part stablehlo.pad (tensor<4x8xf32>, tensor<f32>) -> (tensor<4x8xf32>) {edge_padding_high = array<i64: 0, -1>, edge_padding_low = array<i64: 0, 1>, interior_padding = array<i64: 0, 0>}
// CHECK-NEXT: part stablehlo.transpose (tensor<4x8xf32>) -> (tensor<8x4xf32>)
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_exclusive_add(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 4 : !a4
  %fb = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %pb = axis.product(%fb : !f4)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "scan"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=8, j=4}> params {monoid = "add", exclusive = true} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 4>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 4>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8, %fb : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// An affine scan of 8: the pair is sliced into its a and b halves, which one
// reduce_window reduces together from the identity (1, 0), and the halves
// are concatenated back.
// CHECK-LABEL: part stablehlo.transpose (tensor<8x2xf32>) -> (tensor<2x8xf32>)
// CHECK-NEXT: part stablehlo.slice (tensor<2x8xf32>) -> (tensor<1x8xf32>) {limit_indices = array<i64: 1, 8>, start_indices = array<i64: 0, 0>
// CHECK-NEXT: part stablehlo.slice (tensor<2x8xf32>) -> (tensor<1x8xf32>) {limit_indices = array<i64: 2, 8>, start_indices = array<i64: 1, 0>
// CHECK-NEXT: part stablehlo.constant () -> (tensor<f32>) {value = dense<1.000000e+00> : tensor<f32>}
// CHECK-NEXT: part stablehlo.constant () -> (tensor<f32>) {value = dense<0.000000e+00> : tensor<f32>}
// CHECK-NEXT: part stablehlo.reduce_window (tensor<1x8xf32>, tensor<1x8xf32>, tensor<f32>, tensor<f32>) -> (tensor<1x8xf32>, tensor<1x8xf32>) {padding = dense<{{\[\[}}0, 0], [7, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 8>}
// CHECK-NEXT: part stablehlo.concatenate (tensor<1x8xf32>, tensor<1x8xf32>) -> (tensor<2x8xf32>) {dimension = 0 : i64}
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_affine(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 2 : !a2
  %fb = axis.factor %b : !distributed.logical_mesh_axis<2><2, 1>
  %pb = axis.product(%fb : !f2)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f2) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "scan"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<2>) roles <([i, j])->([i, j]) {i=8, j=2}> params {monoid = "affine"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 8>, array<i64: 2>], layout = [array<i64>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8, %fb : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// An add scan needs no order, so complex elements scan too, from a complex
// zero.
// CHECK-LABEL: part stablehlo.constant () -> (tensor<complex<f32>>) {value = dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>}
// CHECK-NEXT: part stablehlo.reduce_window (tensor<8xcomplex<f32>>, tensor<complex<f32>>) -> (tensor<8xcomplex<f32>>)
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_complex(%arg: !distributed.tensor<complex<f32>>) -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %x = distributed.Tensor axes(%f : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "scan"(%x) axes(%p : !axis.factor_group<8>) roles <([i])->([i]) {i=8}> params {monoid = "add"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>], layout = [array<i64>]}],
      outputs = [{dims = [array<i64: 8>], layout = [array<i64>]}]}}
      : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%f : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A scan_total of 8 batched over 4, a batch digit held: the slice keeps the
// last of the 8 on the local tile, and the output drops the dimension.
// CHECK-LABEL: part stablehlo.slice (tensor<8x2xf32>) -> (tensor<1x2xf32>) {limit_indices = array<i64: 8, 2>, start_indices = array<i64: 7, 0>
// CHECK-NEXT: part stablehlo.reshape (tensor<1x2xf32>) -> (tensor<2xf32>)
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_total(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %f = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %p = axis.product(%f : !f8)
  %b = distributed.LogicalMeshAxes 4 : !a4
  %fb = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %pb = axis.product(%fb : !f4)
  %x = distributed.Tensor axes(%f : !f8, %fb : !f4) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "scan_total"(%x) axes(%p : !axis.factor_group<8>, %pb : !axis.factor_group<4>) roles <([i, j])->([j]) {i=8, j=4}> params {monoid = "add"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 8>, array<i64: 2, 2>], layout = [array<i64: 1, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fb : !f4) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}

// -----

// An affine scan_combine of 4 blocks of 8, the blocks' top digit held alike
// on the totals and the scan: the totals are broadcast over the 8, skipping
// the scan's dimension 1, and composed with it on the pair's halves, the
// totals (aE, bE) first: (aE a, a bE + b).
// CHECK-LABEL: part stablehlo.broadcast_in_dim (tensor<2x2xf32>) -> (tensor<2x8x2xf32>) {broadcast_dimensions = array<i64: 0, 2>}
// CHECK-COUNT-4: part stablehlo.slice (tensor<2x8x2xf32>) -> (tensor<2x8x1xf32>)
// CHECK-NEXT: part stablehlo.multiply (tensor<2x8x1xf32>, tensor<2x8x1xf32>) -> (tensor<2x8x1xf32>)
// CHECK-NEXT: part stablehlo.multiply (tensor<2x8x1xf32>, tensor<2x8x1xf32>) -> (tensor<2x8x1xf32>)
// CHECK-NEXT: part stablehlo.add (tensor<2x8x1xf32>, tensor<2x8x1xf32>) -> (tensor<2x8x1xf32>)
// CHECK-NEXT: part stablehlo.concatenate (tensor<2x8x1xf32>, tensor<2x8x1xf32>) -> (tensor<2x8x2xf32>) {dimension = 2 : i64}
!a4 = !distributed.logical_mesh_axis<4>
!f4 = !axis.axis_factor<!a4, 4, 1>
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
!a2 = !distributed.logical_mesh_axis<2>
!f2 = !axis.axis_factor<!a2, 2, 1>
distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_combine_affine(%arg: !distributed.tensor<f32>) -> !distributed.tensor<f32> {
  %e = distributed.LogicalMeshAxes 4 : !a4
  %fe = axis.factor %e : !distributed.logical_mesh_axis<4><4, 1>
  %pe = axis.product(%fe : !f4)
  %h = distributed.LogicalMeshAxes 4 : !a4
  %fh = axis.factor %h : !distributed.logical_mesh_axis<4><4, 1>
  %ph = axis.product(%fh : !f4)
  %l = distributed.LogicalMeshAxes 8 : !a8
  %fl = axis.factor %l : !distributed.logical_mesh_axis<8><8, 1>
  %pl = axis.product(%fl : !f8)
  %q = distributed.LogicalMeshAxes 2 : !a2
  %fq = axis.factor %q : !distributed.logical_mesh_axis<2><2, 1>
  %pq = axis.product(%fq : !f2)
  %totals = distributed.Tensor axes(%fe : !f4, %fq : !f2) : !distributed.tensor<f32>
  %scan = distributed.Tensor axes(%fh : !f4, %fl : !f8, %fq : !f2) : !distributed.tensor<f32>
  %t = distributed.GrammarTerm "scan_combine"(%totals, %scan) axes(%pe : !axis.factor_group<4>, %ph : !axis.factor_group<4>, %pl : !axis.factor_group<8>, %pq : !axis.factor_group<2>) roles <([i, l], [j, k, l])->([j, k, l]) {i=4, j=4, k=8, l=2}> params {monoid = "affine"} {distributed.term_assignment = {
      mesh = @physical_mesh, digits = [array<i64: 0, 1, 2>],
      inputs = [{dims = [array<i64: 2, 2>, array<i64: 2>], layout = [array<i64: 0, 0>]},
                {dims = [array<i64: 2, 2>, array<i64: 8>, array<i64: 2>], layout = [array<i64: 0, 0>]}],
      outputs = [{dims = [array<i64: 2, 2>, array<i64: 8>, array<i64: 2>], layout = [array<i64: 0, 0>]}]}}
      : (!distributed.tensor<f32>, !distributed.tensor<f32>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%fh : !f4, %fl : !f8, %fq : !f2) : !distributed.tensor<f32>
  return %y : !distributed.tensor<f32>
}
