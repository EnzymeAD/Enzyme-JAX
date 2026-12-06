// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,4;0,4" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEGATIVE-ONE-TENSOR
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,4;0,4 binding=0,1 rollout=true chunks=true chunks-write=true" --distributed-search-lowering-pipeline --distributed-to-stablehlo %s 2>/dev/null | FileCheck %s --check-prefix=LOWER

// One message-passing gather between two dots: axis 0 is the nodes (the
// gather's table rows), 2 the latent, 3 the edge weight's columns and 4 the
// edges. The gather's kernel relates its slots per tensor, and no tensor
// carries both the rows and the edges, so 0 and 4 may share a mesh digit: the
// gather's base case all-gathers the table there.
// CHECK: logical axis 0: primes [2 2 2 2 2 2] conflicts [0 1 2]
// CHECK: logical axis 4: primes [2 2 2 2 2 2 2] conflicts [2 3 4]
// CHECK: plan [2:{0,4} 2:{0,4}]: legal

// negative_one_tensor: the rows and the latent are both on the table.
// NEGATIVE-ONE-TENSOR: plan [2:{0,2}]: illegal: axes 0 and 2 in group 0 conflict

// lower_shared_digits: the plan holding the rows and the edges on both mesh
// axes lowers with the verifier on: each device all-gathers the table's rows
// and gathers its own edges' rows locally.
// LOWER-LABEL: func.func private @main_per_device
// LOWER-SAME: %[[IDS:[^:]*]]: tensor<32x1xi32>
// LOWER: %[[H:.*]] = stablehlo.dot_general
// LOWER: %[[WIDE:.*]] = stablehlo.reshape %[[H]] : (tensor<16x8xf32>) -> tensor<1x16x8xf32>
// LOWER: %[[ALL:.*]] = "stablehlo.all_gather"(%[[WIDE]])
// LOWER: %[[TABLE:.*]] = stablehlo.reshape %[[ALL]] : (tensor<4x16x8xf32>) -> tensor<64x8xf32>
// LOWER: "stablehlo.gather"(%[[TABLE]], %[[IDS]])
// LOWER-NOT: all_reduce
func.func @main(%nodes: tensor<64x8xf32>, %w_node: tensor<8x8xf32>, %w_edge: tensor<8x8xf32>, %senders: tensor<128x1xi32>) -> tensor<128x8xf32> {
  %h = stablehlo.dot_general %nodes, %w_node, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x8xf32>) -> tensor<64x8xf32>
  %g = "stablehlo.gather"(%h, %senders) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 8>}> : (tensor<64x8xf32>, tensor<128x1xi32>) -> tensor<128x8xf32>
  %m = stablehlo.dot_general %g, %w_edge, contracting_dims = [1] x [0] : (tensor<128x8xf32>, tensor<8x8xf32>) -> tensor<128x8xf32>
  return %m : tensor<128x8xf32>
}
