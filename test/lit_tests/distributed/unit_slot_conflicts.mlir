// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --convert-main-to-distributed-function=derive-operators --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s

// A derivation unit's kernel lists the pairs of its partitioning-axis slots
// that may share no mesh factor: the slots of one tensor, and the slots of
// classes the chosen string overlaps. Pairs are written [low, high] and sorted.

// A 64-point fft: the string overlaps classes 0 and 1, and class 2 overlaps
// nothing. The input's slots 0, 1, 2 conflict among themselves, and so do the
// output's slots 3, 4, but the output's sharded slot 4 conflicts with no input
// slot. Slot 5 is the member's own operand sharding's device-local slot, which
// is distinct from the kernel boundary's slot 0, and it conflicts with the
// other input slots 1 and 2 of the member's operand.
// CHECK-LABEL: DistributedFunction
// CHECK: distributed.DistributedKernel
// CHECK-SAME: dim_partitioning_axes = {{\[}}[0, 1, 2]]
// CHECK-NEXT: {{.*}}dim_partitioning_axes = {{\[}}[3, 4]]
// CHECK: distributed.slot_conflicts = [array<i64: 0, 1>, array<i64: 0, 2>, array<i64: 1, 2>, array<i64: 1, 5>, array<i64: 2, 5>, array<i64: 3, 4>]
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// A 2-D 16x16 fft: the string overlaps only the input's class pair (0, 1) and
// the output's (2, 3), so the input's dimension-1 slot 2 and the output's
// dimension-0 slot 3 do not conflict. Slot 6 is the member's own operand
// sharding's device-local slot, distinct from the kernel boundary's, and it
// conflicts with the operand's other slots 1 and 2.
// CHECK-LABEL: DistributedFunction
// CHECK: distributed.DistributedKernel
// CHECK-SAME: dim_partitioning_axes = {{\[}}[0, 1], [2]]
// CHECK-NEXT: {{.*}}dim_partitioning_axes = {{\[}}[3], [4, 5]]
// CHECK: distributed.slot_conflicts = [array<i64: 0, 1>, array<i64: 0, 2>, array<i64: 1, 2>, array<i64: 1, 6>, array<i64: 2, 6>, array<i64: 3, 4>, array<i64: 3, 5>, array<i64: 4, 5>]
func.func @main(%a: tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16, 16] : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
  return %0 : tensor<16x16xcomplex<f32>>
}

// -----

// A batched 4x64 fft: the batch dimension is slot 0 on both tensors, and it
// conflicts with every other slot. Slot 6 is the member's own operand
// sharding's device-local slot, distinct from the kernel boundary's, and it
// conflicts with the operand's other slots 0, 2 and 3.
// CHECK-LABEL: DistributedFunction
// CHECK: distributed.DistributedKernel
// CHECK-SAME: dim_partitioning_axes = {{\[}}[0], [1, 2, 3]]
// CHECK-NEXT: {{.*}}dim_partitioning_axes = {{\[}}[0], [4, 5]]
// CHECK: distributed.slot_conflicts = [array<i64: 0, 1>, array<i64: 0, 2>, array<i64: 0, 3>, array<i64: 0, 4>, array<i64: 0, 5>, array<i64: 0, 6>, array<i64: 1, 2>, array<i64: 1, 3>, array<i64: 2, 3>, array<i64: 2, 6>, array<i64: 3, 6>, array<i64: 4, 5>]
func.func @main(%a: tensor<4x64xcomplex<f32>>) -> tensor<4x64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<4x64xcomplex<f32>>) -> tensor<4x64xcomplex<f32>>
  return %0 : tensor<4x64xcomplex<f32>>
}
