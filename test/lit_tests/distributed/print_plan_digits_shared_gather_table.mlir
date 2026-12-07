// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,4;0,4 binding=0,1 events" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EVENTS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,4;0,4 binding=0,1 rollout=true chunks=true chunks-write=true" --distributed-search-lowering-pipeline --distributed-to-stablehlo %s 2>/dev/null | FileCheck %s --check-prefix=LOWER

// Two gathers of one table, by senders and by receivers: axis 0 is the nodes
// (the table's rows) and 4 the edges. On the plan holding both on both mesh
// axes, each gather's base case all-gathers the table, the same collective of
// the same value.

// The rollout runs that all-gather once: the second gather's kernel (step 3)
// waits on the first one's all-gather events and adds none of its own, and
// the events with the shared ones add up to the sum of parts.
// EVENTS: remark: events
// EVENTS-NEXT: event 0: kernel step 0
// EVENTS-NEXT: event 1: all-gather step 2 piece 0 chain 0
// EVENTS-NEXT: event 2: all-gather step 2 piece 0 chain 1
// EVENTS-NEXT: event 3: kernel step 2 piece 1 {{.*}} inputs [2]
// EVENTS-NEXT: event 4: kernel step 3 piece 1 {{.*}} inputs [2]
// EVENTS-NOT: all-gather
// EVENTS: 2 shared events
// EVENTS: events match the sum of parts

// The lowering emits it once, and both gathers read its result.
// LOWER-LABEL: func.func private @main_per_device
// LOWER-SAME: %[[SENDERS:[^:]*]]: tensor<32x1xi32>, %[[RECEIVERS:[^:]*]]: tensor<32x1xi32>
// LOWER: %[[ALL:.*]] = "stablehlo.all_gather"
// LOWER-NOT: "stablehlo.all_gather"
// LOWER: %[[TABLE:.*]] = stablehlo.reshape %[[ALL]]
// LOWER: "stablehlo.gather"(%[[TABLE]], %[[SENDERS]])
// LOWER: "stablehlo.gather"(%[[TABLE]], %[[RECEIVERS]])
// LOWER-NOT: "stablehlo.all_gather"
func.func @main(%nodes: tensor<64x8xf32>, %w_node: tensor<8x8xf32>, %w_edge: tensor<8x8xf32>,
                %senders: tensor<128x1xi32>, %receivers: tensor<128x1xi32>) -> tensor<128x8xf32> {
  %h = stablehlo.dot_general %nodes, %w_node, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x8xf32>) -> tensor<64x8xf32>
  %from = "stablehlo.gather"(%h, %senders) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 8>}> : (tensor<64x8xf32>, tensor<128x1xi32>) -> tensor<128x8xf32>
  %to = "stablehlo.gather"(%h, %receivers) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 8>}> : (tensor<64x8xf32>, tensor<128x1xi32>) -> tensor<128x8xf32>
  %sum = stablehlo.add %from, %to : tensor<128x8xf32>
  %m = stablehlo.dot_general %sum, %w_edge, contracting_dims = [1] x [0] : (tensor<128x8xf32>, tensor<8x8xf32>) -> tensor<128x8xf32>
  return %m : tensor<128x8xf32>
}
