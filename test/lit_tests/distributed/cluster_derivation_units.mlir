// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --convert-main-to-distributed-function=derive-operators --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s --check-prefix=ON
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --convert-main-to-distributed-function=derive-operators=false --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s --check-prefix=OFF

// With derive-operators, an operator whose chosen string differs from its base
// string is clustered alone into a kernel marked as a unit
// (distributed.derivation_unit); its neighbours cluster normally. Without the
// option nothing is marked. The cases are 2-D and 1-D fft probes, then an fft
// between two other operators.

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
// ON: stablehlo.add
// ON-NOT: derivation_unit
// ON-NOT: slot_conflicts
func.func @main(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
