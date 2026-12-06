// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --split-input-file --verify-each --convert-main-to-distributed-function --materialize-distributed-collectives --cluster-distributed-kernels %s | FileCheck %s

// An optimization barrier is clustered alone, and its kernel's slot conflicts
// relate only the slots of one tensor: its operands are independent values.

// Two weights behind one barrier, as a rematerialized layer groups them, next
// to a scalar constant with no axes. The constant gets a kernel of its own.
// Slot 0 is the shared row axis; the column axes 1 and 2 are on different
// tensors, so the pair (1, 2) is not listed.
// CHECK-LABEL: DistributedFunction
// CHECK: DistributedKernel () <[]>
// CHECK: stablehlo.constant
// CHECK-NEXT: distributed.DistributedYield
// CHECK: DistributedKernel ({{.*}}) <[<dim_partitioning_axes = {{\[}}[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[0], [2]] : unreduced_axes = []>]>
// CHECK: ^bb0
// CHECK-NEXT: stablehlo.optimization_barrier
// CHECK-NEXT: distributed.DistributedYield
// CHECK-NEXT: } {distributed.slot_conflicts = [array<i64: 0, 1>, array<i64: 0, 2>]}
// CHECK-NOT: distributed.slot_conflicts
func.func @main(%x: tensor<8x16xf32>, %w1: tensor<16x32xf32>, %w2: tensor<16x4xf32>) -> (tensor<8x32xf32>, tensor<8x4xf32>, tensor<f32>) {
  %c = stablehlo.constant dense<1.0> : tensor<f32>
  %b:2 = stablehlo.optimization_barrier %w1, %w2 : tensor<16x32xf32>, tensor<16x4xf32>
  %d1 = stablehlo.dot_general %x, %b#0, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
  %d2 = stablehlo.dot_general %x, %b#1, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x4xf32>) -> tensor<8x4xf32>
  return %d1, %d2, %c : tensor<8x32xf32>, tensor<8x4xf32>, tensor<f32>
}

// -----

// A barrier over a value and its transpose: both tensors carry both axes, so
// the one pair is listed.
// CHECK-LABEL: DistributedFunction
// CHECK: stablehlo.optimization_barrier
// CHECK-NEXT: distributed.DistributedYield
// CHECK-NEXT: } {distributed.slot_conflicts = [array<i64: 0, 1>]}
func.func @main(%x: tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<16x8xf32>) {
  %n = stablehlo.negate %x : tensor<8x16xf32>
  %t = stablehlo.transpose %n, dims = [1, 0] : (tensor<8x16xf32>) -> tensor<16x8xf32>
  %b:2 = stablehlo.optimization_barrier %n, %t : tensor<8x16xf32>, tensor<16x8xf32>
  return %b#0, %b#1 : tensor<8x16xf32>, tensor<16x8xf32>
}
