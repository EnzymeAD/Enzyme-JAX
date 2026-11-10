// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --shardy-to-distributed-pipeline="derive-operators whole-program=true" %s 2>/dev/null | FileCheck %s --check-prefixes=CHECK,UNIT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --split-input-file --shardy-to-distributed-pipeline="derive-operators=false whole-program=true" %s 2>/dev/null | FileCheck %s

// The recorded choices and the derive-operators flag only keep the analysis
// builds of the conversion passes consistent, so neither reaches the search.
// The one trace of a derivation that does is the unit mark on the kernel of a
// derived operator (checked with the option on only).
// The fft chain is the one whose conversion records choices (see
// sharding_choice.mlir).
// CHECK-NOT: derive_operators
// CHECK: DistributedFunction
// CHECK-NOT: sharding_choice
// UNIT: distributed.derivation_unit
// CHECK: // -----
sdy.mesh @mesh = <["x"=2]>
func.func @main(%a: tensor<4x8xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %1 = stablehlo.fft %0, type = FFT, length = [4, 8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %2 = stablehlo.add %1, %1 : tensor<4x8xcomplex<f32>>
  return %2 : tensor<4x8xcomplex<f32>>
}

// -----

// Identical source ops are merged before any choice is recorded, with the
// option on or off: the two 8-point ffts of the same operand are one op, so
// only one is analysed and lowered. Were they analysed separately, the second
// fft's neighbour cuts its length-8 axis differently, and the two would record
// different choices.
// CHECK: stablehlo.fft {{.*}}length = [8]
// CHECK-NOT: length = [8]
sdy.mesh @mesh = <["x"=2]>
func.func @main(%a: tensor<4x8xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %1 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %2 = stablehlo.fft %1, type = FFT, length = [4, 8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %3 = stablehlo.add %0, %2 : tensor<4x8xcomplex<f32>>
  return %3 : tensor<4x8xcomplex<f32>>
}
