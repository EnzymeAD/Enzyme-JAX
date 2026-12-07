// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: for links in median hinted optimistic random; do enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --set-distributed-logging="root=%t.dir/$links module-name=m" --distributed-search-strategies="search-rollouts=20 search-moves=100 gain-links=$links" %s -o /dev/null || exit 1; done
// RUN: cat %t.dir/median/m-*/Main/info.json | FileCheck %s --check-prefix=MEDIAN
// RUN: cat %t.dir/hinted/m-*/Main/info.json | FileCheck %s --check-prefix=HINTED
// RUN: cat %t.dir/optimistic/m-*/Main/info.json | FileCheck %s --check-prefix=OPTIMISTIC
// RUN: cat %t.dir/random/m-*/Main/info.json | FileCheck %s --check-prefix=RANDOM
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=20 search-moves=100 gain-links=random search-seed=2 log-progress=true" %s > %t.first 2>&1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=20 search-moves=100 gain-links=random search-seed=2 log-progress=true" %s > %t.second 2>&1
// RUN: FileCheck %s --check-prefix=SAME_SEED < %t.first
// RUN: diff <(sed 's/, [0-9.]* s CPU$//' %t.first) <(sed 's/, [0-9.]* s CPU$//' %t.second)
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e9, 1.0e9], device_flops = 1.0e13, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="gain-links=fastest" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN

// The search's gain-links option, which selects how the repairs' gain
// estimates time communication (lns::GainLinks). Checks are that each mode
// runs, estimates gains and is recorded, and that random links repeat under
// one seed; never which plan a mode finds. Each search's winner is applied
// and verified (--verify-each). The program and mesh are
// print_lns_gains_term_pieces.mlir's: a gather that communicates once the
// nodes are sharded, and a fast mesh digit beside two slow ones.

// Main/info.json sorts its keys: gains, links, then unpriceable.
// MEDIAN: "estimates":{"gains":{{[1-9][0-9]*}},"links":"median",
// HINTED: "estimates":{"gains":{{[1-9][0-9]*}},"links":"hinted",
// OPTIMISTIC: "estimates":{"gains":{{[1-9][0-9]*}},"links":"optimistic",
// RANDOM: "estimates":{"gains":{{[1-9][0-9]*}},"links":"random",

// Two searches with random links and one seed print the same progress, winner
// and counters, all but the end line's CPU seconds.
// SAME_SEED: distributed-search-strategies: lns: {{[0-9]+}} rollouts, {{[0-9]+}} moves,

// UNKNOWN: error: distributed-search-strategies: unknown gain-links 'fastest' (known: median, hinted, optimistic, random)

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
