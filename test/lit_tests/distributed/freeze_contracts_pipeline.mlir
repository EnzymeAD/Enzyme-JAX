// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline --distributed-to-stablehlo %s 2>/dev/null | FileCheck %s --check-prefix=FROZEN

// Main's declared layouts survive the search and the export unchanged, and
// the frozen boundaries cost collectives: the argument layouts shard the
// matmul's rows differently from the result layout, so no candidate avoids them.
// FROZEN-LABEL: func.func @main
// FROZEN-SAME: %arg0: tensor<8x4xf32> {mhlo.sharding = "{devices=[2,1,2]<=[4] last_tile_dim_replicate}"}
// FROZEN-SAME: %arg1: tensor<4x8xf32> {mhlo.sharding = "{devices=[1,2,2]<=[2,2]T(1,0) last_tile_dim_replicate}"}
// FROZEN-SAME: -> (tensor<8x8xf32> {mhlo.sharding = "{devices=[2,1,2]<=[2,2]T(1,0) last_tile_dim_replicate}"})
// FROZEN-LABEL: func.func private @main_per_device
// FROZEN: stablehlo.{{all_gather|all_to_all|all_reduce|collective_permute|reduce_scatter}}

module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {}]>}) {
    %e = stablehlo.exponential %x : tensor<8x4xf32>
    %d = stablehlo.dot_general %e, %w, contracting_dims = [1] x [0] : (tensor<8x4xf32>, tensor<4x8xf32>) -> tensor<8x8xf32>
    return %d : tensor<8x8xf32>
  }
}
