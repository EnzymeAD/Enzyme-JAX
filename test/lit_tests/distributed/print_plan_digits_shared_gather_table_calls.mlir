// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,3;0,3 binding=0,1 events" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EVENTS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,3;0,3 binding=0,1 rollout=true chunks=true chunks-write=true" --distributed-search-lowering-pipeline --distributed-to-stablehlo %s 2>/dev/null | FileCheck %s --check-prefix=LOWER

// A layer that gathers its table twice, called twice on the same table: axis
// 0 is the nodes (the table's rows) and 3 the edges. The two gathers in one
// call share an all-gather, but each call runs its own, since collectives
// merge only within one block and a callee's body runs once per call.

// EVENTS: remark: events
// EVENTS-NEXT: event 0: kernel step 0
// EVENTS-NEXT: event 1: all-gather step 2 piece 0 chain 0
// EVENTS-NEXT: event 2: all-gather step 2 piece 0 chain 1
// EVENTS-NEXT: event 3: kernel step 2 piece 1 {{.*}} inputs [2]
// EVENTS-NEXT: event 4: kernel step 3 piece 1 {{.*}} inputs [2]
// EVENTS-NEXT: event 5: kernel step 4
// EVENTS-NEXT: event 6: all-gather step 5 piece 0 chain 0
// EVENTS-NEXT: event 7: all-gather step 5 piece 0 chain 1
// EVENTS-NEXT: event 8: kernel step 5 piece 1 {{.*}} inputs [7]
// EVENTS-NEXT: event 9: kernel step 6 piece 1 {{.*}} inputs [7]
// EVENTS: 4 shared events
// EVENTS: events match the sum of parts

// LOWER-LABEL: func.func private @layer
// LOWER: "stablehlo.all_gather"
// LOWER-NOT: "stablehlo.all_gather"
// LOWER-LABEL: func.func private @main_per_device
// LOWER-NOT: "stablehlo.all_gather"
// LOWER: call @layer
// LOWER: call @layer
func.func private @layer(%h: tensor<64x8xf32>, %senders: tensor<128x1xi32>, %receivers: tensor<128x1xi32>) -> tensor<128x8xf32> {
  %from = "stablehlo.gather"(%h, %senders) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 8>}> : (tensor<64x8xf32>, tensor<128x1xi32>) -> tensor<128x8xf32>
  %to = "stablehlo.gather"(%h, %receivers) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 8>}> : (tensor<64x8xf32>, tensor<128x1xi32>) -> tensor<128x8xf32>
  %sum = stablehlo.add %from, %to : tensor<128x8xf32>
  return %sum : tensor<128x8xf32>
}
func.func @main(%nodes: tensor<64x8xf32>, %w_node: tensor<8x8xf32>,
                %senders: tensor<128x1xi32>, %receivers: tensor<128x1xi32>) -> (tensor<128x8xf32>, tensor<128x8xf32>) {
  %h = stablehlo.dot_general %nodes, %w_node, contracting_dims = [1] x [0] : (tensor<64x8xf32>, tensor<8x8xf32>) -> tensor<64x8xf32>
  %first = func.call @layer(%h, %senders, %receivers) : (tensor<64x8xf32>, tensor<128x1xi32>, tensor<128x1xi32>) -> tensor<128x8xf32>
  %second = func.call @layer(%h, %senders, %receivers) : (tensor<64x8xf32>, tensor<128x1xi32>, tensor<128x1xi32>) -> tensor<128x8xf32>
  return %first, %second : tensor<128x8xf32>, tensor<128x8xf32>
}
