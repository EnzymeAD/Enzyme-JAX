// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --convert-main-to-distributed-function=derive-operators --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s --check-prefix=ON
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --convert-main-to-distributed-function=derive-operators=false --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s --check-prefix=OFF

// With derive-operators, an operator whose chosen string differs from its base
// string is clustered alone into a kernel marked as a unit
// (distributed.derivation_unit); its neighbours cluster normally. Without the
// option nothing is marked. The cases are 2-D and 1-D fft probes, then an fft
// between two other operators. A term whose base case communicates is also
// clustered alone, unmarked, with or without the option; other terms cluster
// with their neighbours.

// A 4x8 fft, length [8]: its kernel is a marked singleton.
// ON-LABEL: DistributedFunction
// ON: DistributedKernel ({{.*}}) <[<dim_partitioning_axes = {{\[}}[0], [1, 2, 3]]
// ON-NEXT: -> ({{.*}}) <[<dim_partitioning_axes = {{\[}}[0], [4, 5]]
// ON: ^bb0
// ON-NEXT: stablehlo.fft {{.*}}length = [8]
// ON-NEXT: distributed.DistributedYield
// ON-NEXT: } {distributed.derivation_unit{{.*}}}
// ON-NOT: DistributedKernel
// OFF-LABEL: DistributedFunction
// OFF-NOT: distributed.derivation_unit
// OFF-NOT: distributed.slot_conflicts
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}

// -----

// A 64-point fft.
// ON-LABEL: DistributedFunction
// ON: DistributedKernel
// ON: stablehlo.fft {{.*}}length = [64]
// ON-NEXT: distributed.DistributedYield
// ON-NEXT: } {distributed.derivation_unit{{.*}}}
// ON-NOT: DistributedKernel
// OFF-LABEL: DistributedFunction
// OFF-NOT: distributed.derivation_unit
// OFF-NOT: distributed.slot_conflicts
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// An fft between an add and a negate: the neighbours stay in unmarked kernels
// of their own and only the fft's kernel is a unit.
// ON-LABEL: DistributedFunction
// ON: DistributedKernel
// ON: stablehlo.add
// ON-NEXT: distributed.DistributedYield
// ON-NEXT: }
// ON-NOT: derivation_unit
// ON-NOT: slot_conflicts
// ON: DistributedKernel
// ON: stablehlo.fft
// ON-NEXT: distributed.DistributedYield
// ON-NEXT: } {distributed.derivation_unit{{.*}}}
// ON: DistributedKernel
// ON: stablehlo.negate
// ON-NEXT: distributed.DistributedYield
// ON-NEXT: }
// ON-NOT: derivation_unit
// ON-NOT: slot_conflicts
// OFF-LABEL: DistributedFunction
// OFF-NOT: distributed.derivation_unit
// OFF-NOT: distributed.slot_conflicts
func.func @main(%a: tensor<4x8xcomplex<f32>>, %b: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.add %a, %b : tensor<4x8xcomplex<f32>>
  %1 = stablehlo.fft %0, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %2 = stablehlo.negate %1 : tensor<4x8xcomplex<f32>>
  return %2 : tensor<4x8xcomplex<f32>>
}

// -----

// Two chained ffts: without the option they cluster into one kernel, with it each is a
// singleton kernel of its own.
// ON-LABEL: DistributedFunction
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: stablehlo.fft {{.*}}type = FFT
// ON-NEXT: distributed.DistributedYield
// ON-NEXT: } {distributed.derivation_unit{{.*}}}
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: stablehlo.fft {{.*}}type = IFFT
// ON-NEXT: distributed.DistributedYield
// ON-NEXT: } {distributed.derivation_unit{{.*}}}
// ON-NOT: DistributedKernel
// OFF-LABEL: DistributedFunction
// OFF: DistributedKernel
// OFF: ^bb0
// OFF-NEXT: stablehlo.fft {{.*}}type = FFT
// OFF-NEXT: stablehlo.fft {{.*}}type = IFFT
// OFF-NEXT: distributed.DistributedYield
// OFF-NOT: slot_conflicts
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %1 = stablehlo.fft %0, type = IFFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %1 : tensor<4x8xcomplex<f32>>
}

// -----

// An operator without derivation rules is never a unit, with the option on.
// ON-LABEL: DistributedFunction
// OFF-LABEL: DistributedFunction
// ON: stablehlo.add
// ON-NOT: derivation_unit
// ON-NOT: slot_conflicts
func.func @main(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// A stencil term between two elementwise ops: its base case communicates, so
// its kernel holds the term alone, unmarked so that it lowers as a term kernel.
// ON-LABEL: DistributedFunction
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: stablehlo.exponential
// ON-NEXT: distributed.DistributedYield
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: distributed.Term "stencil"
// ON-NEXT: distributed.DistributedYield
// ON-NEXT: }
// ON-NOT: derivation_unit
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: stablehlo.negate
// ON-NEXT: distributed.DistributedYield
// OFF-LABEL: DistributedFunction
// OFF: DistributedKernel
// OFF: ^bb0
// OFF-NEXT: stablehlo.exponential
// OFF-NEXT: distributed.DistributedYield
// OFF: DistributedKernel
// OFF: ^bb0
// OFF-NEXT: distributed.Term "stencil"
// OFF-NEXT: distributed.DistributedYield
// OFF-NEXT: }
// OFF-NOT: derivation_unit
// OFF: DistributedKernel
// OFF: ^bb0
// OFF-NEXT: stablehlo.negate
// OFF-NEXT: distributed.DistributedYield
func.func @main(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %e = stablehlo.exponential %a : tensor<64x32xf32>
  %0 = distributed.Term "stencil"(%e, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 1} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  %n = stablehlo.negate %0 : tensor<64x32xf32>
  return %n : tensor<64x32xf32>
}

// -----

// A twiddle term's base case doesn't communicate (every axis is parallel), so
// it shares a kernel with its neighbours.
// ON-LABEL: DistributedFunction
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: stablehlo.negate
// ON-NEXT: distributed.Term "twiddle"
// ON-NEXT: stablehlo.negate
// ON-NEXT: distributed.DistributedYield
// OFF-LABEL: DistributedFunction
// OFF: DistributedKernel
// OFF: ^bb0
// OFF-NEXT: stablehlo.negate
// OFF-NEXT: distributed.Term "twiddle"
// OFF-NEXT: stablehlo.negate
// OFF-NEXT: distributed.DistributedYield
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %e = stablehlo.negate %a : tensor<4x8xcomplex<f32>>
  %0 = distributed.Term "twiddle"(%e) roles <([i, j])->([i, j]) {i=4, j=8}> : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %n = stablehlo.negate %0 : tensor<4x8xcomplex<f32>>
  return %n : tensor<4x8xcomplex<f32>>
}

// -----

// A stencil term between two transposes: the first is read only by the term
// and the second reads only the term, so both are glue and share its term
// kernel.
// ON-LABEL: DistributedFunction
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: stablehlo.transpose
// ON-NEXT: distributed.Term "stencil"
// ON-NEXT: stablehlo.transpose
// ON-NEXT: distributed.DistributedYield
// ON-NOT: DistributedKernel
func.func @main(%a: tensor<32x64xf32>, %k: tensor<3x3xf32>) -> tensor<32x64xf32> {
  %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<32x64xf32>) -> tensor<64x32xf32>
  %0 = distributed.Term "stencil"(%t, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 1} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  %r = stablehlo.transpose %0, dims = [1, 0] : (tensor<64x32xf32>) -> tensor<32x64xf32>
  return %r : tensor<32x64xf32>
}

// -----

// A transpose that feeds a stencil term and another op is not glue, since two
// kernels would need its value. It stays out of the term's kernel and clusters
// with the other op.
// ON-LABEL: DistributedFunction
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: stablehlo.transpose
// ON-NEXT: stablehlo.negate
// ON-NEXT: distributed.DistributedYield
// ON: DistributedKernel
// ON: ^bb0
// ON-NEXT: distributed.Term "stencil"
// ON-NEXT: distributed.DistributedYield
func.func @main(%a: tensor<32x64xf32>, %k: tensor<3x3xf32>) -> (tensor<64x32xf32>, tensor<64x32xf32>) {
  %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<32x64xf32>) -> tensor<64x32xf32>
  %0 = distributed.Term "stencil"(%t, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 1} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  %n = stablehlo.negate %t : tensor<64x32xf32>
  return %0, %n : tensor<64x32xf32>, tensor<64x32xf32>
}
