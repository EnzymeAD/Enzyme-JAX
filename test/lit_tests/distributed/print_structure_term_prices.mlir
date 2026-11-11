// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-print-structure=price-terms %s 2>&1 >/dev/null | FileCheck %s

// With price-terms, distributed-print-structure also reports the latency of
// each registered key's base term, priced from the key alone: with nothing
// held, with the first mesh digit holding a batch digit (a digit of the
// term's batch, which keys peel), and for a twiddle with it holding a role
// digit. The checks match any price, so they don't pin the cost model.

distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}

// A dft of 8 points: the all-local price and the held batch digit price.
// CHECK-LABEL: remark: term price of dft roles {{.*}}{i=8, j=8}
// CHECK-NEXT: all-local {{[0-9]+\.[0-9]+}}
// CHECK-NEXT: one held batch digit {{[0-9]+\.[0-9]+}}
func.func @dft_8(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// A larger dft: the same lines at a different key.
// CHECK-LABEL: remark: term price of dft roles {{.*}}{i=16, j=16}
// CHECK-NEXT: all-local {{[0-9]+\.[0-9]+}}
// CHECK-NEXT: one held batch digit {{[0-9]+\.[0-9]+}}
func.func @dft_16(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// A twiddle also prices with a mesh digit holding one of its role digits, a
// distributed price. The relayout beside it is priced elsewhere, so it gets
// no price line.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}

// CHECK-LABEL: remark: term price of twiddle roles {{.*}}{i=2, j=4}
// CHECK-NEXT: all-local {{[0-9]+\.[0-9]+}}
// CHECK-NEXT: one held batch digit {{[0-9]+\.[0-9]+}}
// CHECK-NEXT: one held role digit {{[0-9]+\.[0-9]+}}
// CHECK-NOT: term price of relayout
!a2 = !distributed.logical_mesh_axis<2>
!a4 = !distributed.logical_mesh_axis<4>
!f2 = !axis.axis_factor<!a2, 2, 1>
!f4 = !axis.axis_factor<!a4, 4, 1>
func.func @twiddle_then_relayout() -> !distributed.tensor<complex<f32>> {
  %a = distributed.LogicalMeshAxes 2 : !a2
  %b = distributed.LogicalMeshAxes 4 : !a4
  %c = distributed.LogicalMeshAxes 2 : !a2
  %d = distributed.LogicalMeshAxes 4 : !a4
  %af = axis.factor %a : !distributed.logical_mesh_axis<2><2, 1>
  %bf = axis.factor %b : !distributed.logical_mesh_axis<4><4, 1>
  %cf = axis.factor %c : !distributed.logical_mesh_axis<2><2, 1>
  %df = axis.factor %d : !distributed.logical_mesh_axis<4><4, 1>
  %ai = axis.product(%af : !f2)
  %bi = axis.product(%bf : !f4)
  %ci = axis.product(%cf : !f2)
  %di = axis.product(%df : !f4)
  %x = distributed.Tensor axes(%af : !f2, %bf : !f4) : !distributed.tensor<complex<f32>>
  %t = distributed.GrammarTerm "twiddle"(%x) axes(%ai : !axis.factor_group<2>, %bi : !axis.factor_group<4>) roles <([i, j])->([i, j]) {i=2, j=4}> : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %y = distributed.Tensor of %t axes(%af : !f2, %bf : !f4) : !distributed.tensor<complex<f32>>
  %r = distributed.GrammarTerm "relayout"(%y) axes(%ai : !axis.factor_group<2>, %bi : !axis.factor_group<4>, %ci : !axis.factor_group<2>, %di : !axis.factor_group<4>) roles <([i, j])->([k, l]) {i=2, j=4, k=2, l=4}> : (!distributed.tensor<complex<f32>>) -> !distributed.term_output
  %z = distributed.Tensor of %r axes(%cf : !f2, %df : !f4) : !distributed.tensor<complex<f32>>
  return %z : !distributed.tensor<complex<f32>>
}

// -----

// A mesh with no axes has no digit to hold, so only the all-local price is
// reported.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}

// CHECK-LABEL: remark: term price of dft roles {{.*}}{i=8, j=8}
// CHECK-NEXT: all-local {{[0-9]+\.[0-9]+}}
// CHECK-NOT: one held
func.func @dft_no_axes(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
