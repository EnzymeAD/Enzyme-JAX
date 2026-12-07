// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3 binding=0 gains=true gain-links=hinted" %s -o /dev/null 2>&1 | FileCheck %s --check-prefixes=HINTED,LOCAL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3 binding=0 gains=true gain-links=median" %s -o /dev/null 2>&1 | FileCheck %s --check-prefixes=MEDIAN,LOCAL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3 binding=0 gains=true gain-links=optimistic" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OPTIMISTIC
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3 binding=0 gains=true gain-links=random" %s -o /dev/null > %t.random.first 2>&1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3 binding=0 gains=true gain-links=random" %s -o /dev/null > %t.random.second 2>&1
// RUN: FileCheck %s --check-prefix=RANDOM < %t.random.first
// RUN: diff %t.random.first %t.random.second
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3 binding=0 gains=true gain-links=fastest" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN

// The gain estimate (lns::GainEstimator) of a communicating gather under each
// gain-links mode. Each RUN line is one case, named by its check prefix.
//
// The program is one message-passing step: a node MLP, a gather of its
// result by sender, an edge MLP and a scatter-add by receiver. Axis 0 is the
// nodes (the gather's table rows), 1 the node MLP's contraction and 3 the
// edges. The mesh has two link classes: mesh digit 0 at 100 B/ns, and mesh
// digits 1 and 2 at 1 B/ns, so the median link is the slow one, as on a
// multi-node GPU mesh.
//
// The draft keeps the edges {3} on the fast mesh digit 0. Adding the nodes to
// that group halves the node MLP and makes the gather's base case all-gather
// the table there, so the gather becomes a term kernel whose pieces hold a
// collective (KernelCost::pieces). The critical-path model gains from it.

// hinted: the gather's all-gather is communication on the group's hinted fast
// link, so the estimate gains, as the model does.
// HINTED: remark: gains draft [2:{3}] hints [0] model
// HINTED: 0:2 into 0: gain {{[0-9][^ ]*}} saved {{[^ ]+}} added {{[0-9][^ ]*}} model {{[0-9]}}

// median: the gather's whole price, its all-gather at the slow median link
// included, counts as kernel time, so the saving goes negative and the
// estimate's sign disagrees with the model's.
// MEDIAN: remark: gains draft [2:{3}] hints [0] model
// MEDIAN: 0:2 into 0: gain -{{[^ ]+}} saved -{{[^ ]+}} added 0 model {{[0-9]}}

// local: the node MLP's contraction axis adds an all-reduce edge and no
// communicating term, so hinted and median estimate it alike.
// LOCAL: 1:2 into 0: gain 42444.2 saved 53687.1 added 11242.9 model 42444.2

// optimistic: every share is on the fastest link, so a new group, which has
// no hint, costs what the fast group 0 does.
// OPTIMISTIC: 1:2 into 0: gain [[GAIN:[^ ]+]] saved
// OPTIMISTIC-NEXT: 1:2 into new: gain [[GAIN]] saved

// random: a fixed seed draws the same links in two prints.
// RANDOM: remark: gains draft [2:{3}] hints [0] model
// RANDOM: 0:2 into 0: gain

// UNKNOWN: error: unknown gain-links 'fastest' (known: median, hinted, optimistic, random)

func.func @main(%nodes: tensor<256x4096xf32>, %w_node: tensor<4096x512xf32>, %w_edge: tensor<512x512xf32>,
                %senders: tensor<512x1xi32>, %receivers: tensor<512x1xi32>) -> tensor<256x512xf32> {
  %h = stablehlo.dot_general %nodes, %w_node, contracting_dims = [1] x [0] : (tensor<256x4096xf32>, tensor<4096x512xf32>) -> tensor<256x512xf32>
  %g = "stablehlo.gather"(%h, %senders) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 512>}> : (tensor<256x512xf32>, tensor<512x1xi32>) -> tensor<512x512xf32>
  %m = stablehlo.dot_general %g, %w_edge, contracting_dims = [1] x [0] : (tensor<512x512xf32>, tensor<512x512xf32>) -> tensor<512x512xf32>
  %zero = stablehlo.constant dense<0.0> : tensor<256x512xf32>
  %s = "stablehlo.scatter"(%zero, %receivers, %m) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }) : (tensor<256x512xf32>, tensor<512x1xi32>, tensor<512x512xf32>) -> tensor<256x512xf32>
  return %s : tensor<256x512xf32>
}
