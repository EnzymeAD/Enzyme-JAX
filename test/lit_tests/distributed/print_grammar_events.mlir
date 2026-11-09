// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-grammar-operators=events %s 2>&1 >/dev/null | FileCheck %s

// distributed-print-grammar-operators=events reports the events of each
// operator axis, in axis order: what a mesh digit held on that axis costs the
// operator. They are derived from the base signature (parallel is free, local
// changes the layout, reduce reduces, custom-terminal exchanges).

// A DFT of one dimension: the transformed input and output axes are local, so
// both change.
// CHECK: remark: grammar dft axes {{.*}} signature [local, local]
// CHECK-NEXT: events: [change, change]
func.func @dft(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// A batched DFT: the leading batch axis is shared by both sides and is free.
// CHECK: remark: grammar dft axes {{.*}} signature [parallel, local, local]
// CHECK-NEXT: events: [free, change, change]
func.func @batched_dft(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// A contraction axis reduces; the other axes are free.
// CHECK: remark: grammar sdy.stablehlo.dot_general {{.*}} signature [parallel, parallel, reduce(add)]
// CHECK-NEXT: events: [free, free, reduce(add)]
func.func @dot_general(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// A twiddle term shards every axis without communication. Terms of derivation
// IR report their events only.
// CHECK-LABEL: remark: term twiddle events: [free, free]
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
func.func @twiddle_term() -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %b = distributed.LogicalMeshAxes 8 : !a8
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<8><8, 1>
  %ai = axis.product(%af : !f8)
  %bi = axis.product(%bf : !f8)
  %x = distributed.Tensor axes(%af : !f8, %bf : !f8) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%ai : !axis.factor_group<8>, %bi : !axis.factor_group<8>) roles <([i, j])->([i, j]) {i=8, j=8}> : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f8, %bf : !f8) : !distributed.tensor<complex<f32>>
  return %y : !distributed.tensor<complex<f32>>
}

// -----

// A relayout term's custom-terminal axes exchange.
// CHECK-LABEL: remark: term relayout events: [exchange, exchange]
!a8 = !distributed.logical_mesh_axis<8>
!f8 = !axis.axis_factor<!a8, 8, 1>
func.func @relayout_term() -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 8 : !a8
  %c = distributed.LogicalMeshAxes 8 : !a8
  %af = axis.factor %a : !distributed.logical_mesh_axis<8><8, 1>
  %cf = axis.factor %c : !distributed.logical_mesh_axis<8><8, 1>
  %ai = axis.product(%af : !f8)
  %ci = axis.product(%cf : !f8)
  %u = distributed.Tensor axes(%af : !f8) : !distributed.tensor<complex<f32>>
  %r = distributed.GrammarTerm "relayout"(%u) axes(%ai : !axis.factor_group<8>, %ci : !axis.factor_group<8>) roles <([i])->([j]) {i=8, j=8}> : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %z = distributed.Tensor of %r axes(%cf : !f8) : !distributed.tensor<complex<f32>>
  return %z : !distributed.tensor<complex<f32>>
}
