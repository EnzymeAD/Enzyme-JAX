// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --distributed-search-strategies="search-strategy=beam beam-size=4" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline=finalize-schedule=true --distributed-to-stablehlo %s 2>/dev/null | FileCheck %s --check-prefix=FROZEN
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=beam beam-size=4" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline=finalize-schedule=true --distributed-to-stablehlo %s 2>/dev/null | FileCheck %s --check-prefix=WHOLE

// Main's declared layouts survive the search and the export unchanged, and
// each of the three frozen boundaries costs one collective: the body alone
// needs none (see WHOLE).
// FROZEN-LABEL: func.func @main
// FROZEN-SAME: %arg0: tensor<8x4xf32> {mhlo.sharding = "{devices=[2,1,2]<=[4] last_tile_dim_replicate}"}
// FROZEN-SAME: %arg1: tensor<4x8xf32> {mhlo.sharding = "{devices=[1,2,2]<=[2,2]T(1,0) last_tile_dim_replicate}"}
// FROZEN-SAME: -> (tensor<8x8xf32> {mhlo.sharding = "{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"})
// FROZEN-LABEL: func.func private @main_per_device
// FROZEN-COUNT-3: stablehlo.{{all_gather|all_to_all|all_reduce|collective_permute|reduce_scatter}}
// FROZEN-NOT: stablehlo.{{all_gather|all_to_all|all_reduce|collective_permute|reduce_scatter}}

// With whole-program control the declared layouts are not kept, and the
// search lays the boundary out to need no collective.
// WHOLE-LABEL: func.func @main
// WHOLE-NOT: last_tile_dim_replicate
// WHOLE-NOT: stablehlo.{{all_gather|all_to_all|all_reduce|collective_permute|reduce_scatter}}
module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {}]>}) {
    %e = stablehlo.exponential %x : tensor<8x4xf32>
    %d = stablehlo.dot_general %e, %w, contracting_dims = [1] x [0] : (tensor<8x4xf32>, tensor<4x8xf32>) -> tensor<8x8xf32>
    return %d : tensor<8x8xf32>
  }
}
