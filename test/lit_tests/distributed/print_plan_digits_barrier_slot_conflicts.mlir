// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2,3" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1,2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEGATIVE-ONE-TENSOR
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2,3 binding=0 rollout=true chunks=true chunks-write=true" --distributed-search-lowering-pipeline --distributed-to-stablehlo %s 2>/dev/null | FileCheck %s --check-prefix=LOWER

// Two weights behind one optimization barrier, each read by its own dot, as a
// rematerialized layer's weights are: axis 0 is the batch, 1 the shared rows,
// 2 and 3 the two weights' columns. Only the barrier holds both column axes,
// and it relates each operand to its own result alone, so 2 and 3 may share a
// mesh digit, as Megatron-style tensor parallelism shards two weights' output
// columns on the same devices.
// CHECK: logical axis 0: primes [2 2 2] conflicts [0 1 2 3]
// CHECK: logical axis 1: primes [2 2 2 2] conflicts [0 1 2 3]
// CHECK: logical axis 2: primes [2 2 2 2 2] conflicts [0 1 2]
// CHECK: logical axis 3: primes [2 2] conflicts [0 1 3]
// CHECK: plan [2:{2,3}]: legal

// negative_one_tensor: axes on one operand of the barrier still conflict.
// NEGATIVE-ONE-TENSOR: plan [2:{1,2}]: illegal: axes 1 and 2 in group 0 conflict

// lower_shared_digit: the plan sharing a digit between the two column axes
// lowers with the verifier on, the barrier holding each weight's half.
// LOWER-LABEL: func.func private @main_per_device
// LOWER-SAME: %[[X:.*]]: tensor<8x16xf32>, %[[W1:.*]]: tensor<16x16xf32>, %[[W2:.*]]: tensor<16x2xf32>
// LOWER-NEXT: %[[B:.*]]:2 = stablehlo.optimization_barrier %[[W1]], %[[W2]] : tensor<16x16xf32>, tensor<16x2xf32>
// LOWER-NEXT: stablehlo.dot_general %[[X]], %[[B]]#0
// LOWER-NEXT: stablehlo.dot_general %[[X]], %[[B]]#1
func.func @main(%x: tensor<8x16xf32>, %w1: tensor<16x32xf32>, %w2: tensor<16x4xf32>) -> (tensor<8x32xf32>, tensor<8x4xf32>) {
  %b:2 = stablehlo.optimization_barrier %w1, %w2 : tensor<16x32xf32>, tensor<16x4xf32>
  %d1 = stablehlo.dot_general %x, %b#0, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
  %d2 = stablehlo.dot_general %x, %b#1, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x4xf32>) -> tensor<8x4xf32>
  return %d1, %d2 : tensor<8x32xf32>, tensor<8x4xf32>
}
