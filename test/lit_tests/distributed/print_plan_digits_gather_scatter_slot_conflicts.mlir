// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,5,6;0,5,6" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEGATIVE-ONE-TENSOR
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,5,6;0,5,6 binding=0,1 rollout=true chunks=true chunks-write=true" --distributed-search-lowering-pipeline --distributed-to-stablehlo %s 2>/dev/null | FileCheck %s --check-prefix=LOWER

// One message-passing step (node MLP, gather by sender, edge MLP, segment sum
// by receiver, node MLP): axis 0 is the nodes (the gather's table rows), 2
// the node MLP's latent, 5 the edges and 6 the nodes the scatter adds into.
// The gather's and the scatter's kernels relate their slots per tensor, and no
// tensor carries both the rows and the edges, so 0, 5 and 6 may share a mesh
// digit: the gather's base case all-gathers the table there, and the
// scatter's reduce-scatters its sum.
// CHECK: logical axis 0: primes [2 2 2 2 2 2] conflicts [0 1 2]
// CHECK: logical axis 5: primes [2 2 2 2 2 2 2] conflicts [2 3 5]
// CHECK: logical axis 6: primes [2 2 2 2 2 2] conflicts [3 4 6]
// CHECK: plan [2:{0,5,6} 2:{0,5,6}]: legal

// negative_one_tensor: the rows and the latent are both on the table.
// NEGATIVE-ONE-TENSOR: plan [2:{0,2}]: illegal: axes 0 and 2 in group 0 conflict

// lower_shared_digits: the plan holding the rows and the edges on both mesh
// axes lowers with the verifier on. Each device all-gathers the table's rows
// and gathers its own edges' rows locally, then scatters its edges' messages
// into -0.0 over every row, and a reduce-scatter returns it its own rows.
// LOWER-LABEL: func.func private @main_per_device
// LOWER-SAME: %[[SENDERS:[^:]*]]: tensor<32x1xi32>, %[[RECEIVERS:[^:]*]]: tensor<32x1xi32>
// LOWER: %[[ALL:.*]] = "stablehlo.all_gather"
// LOWER: %[[TABLE:.*]] = stablehlo.reshape %[[ALL]] : (tensor<4x16x8xf32>) -> tensor<64x8xf32>
// LOWER: "stablehlo.gather"(%[[TABLE]], %[[SENDERS]])
// LOWER: %[[S:.*]] = "stablehlo.scatter"(%{{.*}}, %[[RECEIVERS]], %{{.*}})
// LOWER: -> tensor<64x8xf32>
// LOWER: %[[WIDE:.*]] = stablehlo.reshape %[[S]] : (tensor<64x8xf32>) -> tensor<4x16x8xf32>
// LOWER: "stablehlo.reduce_scatter"(%[[WIDE]])
// LOWER-NOT: all_reduce
func.func @main(%nodes: tensor<64x8xf32>, %w_node: tensor<8x8xf32>, %w_edge: tensor<8x8xf32>, %w_out: tensor<8x8xf32>,
                %senders: tensor<128x1xi32>, %receivers: tensor<128x1xi32>) -> tensor<64x8xf32> {
  %h = stablehlo.dot_general %nodes, %w_node, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x8xf32>) -> tensor<64x8xf32>
  %g = "stablehlo.gather"(%h, %senders) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 8>}> : (tensor<64x8xf32>, tensor<128x1xi32>) -> tensor<128x8xf32>
  %m = stablehlo.dot_general %g, %w_edge, contracting_dims = [1] x [0] : (tensor<128x8xf32>, tensor<8x8xf32>) -> tensor<128x8xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<64x8xf32>
  %s = "stablehlo.scatter"(%zero, %receivers, %m) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }) : (tensor<64x8xf32>, tensor<128x1xi32>, tensor<128x8xf32>) -> tensor<64x8xf32>
  %out = stablehlo.dot_general %s, %w_out, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x8xf32>) -> tensor<64x8xf32>
  return %out : tensor<64x8xf32>
}
