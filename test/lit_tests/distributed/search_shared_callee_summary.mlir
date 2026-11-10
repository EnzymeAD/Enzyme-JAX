// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=testmod" --distributed-search-strategies="search-strategy=beam beam-size=8 check-parts=all" %s -o /dev/null 2>/dev/null
// RUN: uid=$(sed -n 's/.*"best_candidate_uid":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json) && cat %t.dir/testmod-*/Candidates/$uid/info.json > %t.winner.json && cat %t.dir/testmod-*/Candidates/$uid/parts.json > %t.parts.json
// RUN: FileCheck %s --check-prefix=WINNER < %t.winner.json
// RUN: test $(sed -n 's/.*"total_time":\([0-9]*\).*/\1/p' %t.winner.json) -le 2176000
// RUN: FileCheck %s --check-prefix=CALLS --implicit-check-not='"multiplicity":1,' < %t.parts.json

// The search runs with check-parts=all (see search_leaf_parts.mlir). A function
// called from two call sites runs its kernels and edges once per call path, so
// every kernel and collective in the winner's parts.json has multiplicity 2
// here, since main calls the layer twice.
// CALLS: "multiplicity":2

// The shared-callee fixture of search_mode_shared_callee_split.mlir: one
// layer function called twice from main. This checks that a search winner's
// summary covers the compute inside each call's callee, once per call site,
// whichever candidate wins:
//   - the winner is at least as good as keeping every compute op inside the
//     callee: its sum is at most 2176000ns, which is what the winner found
//     here costs: its three kernels (matmul 1024000ns, the reshape-multiply-
//     reshape 32000ns and the add 32000ns) each run twice, so
//     2 * (1024000 + 32000 + 32000) = 2176000 (the last RUN line);
//   - its summary reports no communication and a compute time that is its
//     whole total time (WINNER), so the compute inside the calls is counted.
// WINNER: "summary":{"communication_time":0,"compute_time":[[TOTAL:[1-9][0-9]*]],"total_time":[[TOTAL]]}

module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func private @layer(%h: tensor<8x16xf32>, %w: tensor<16x16xf32>, %cos: tensor<8x4x4xf32>) -> tensor<8x16xf32> {
    %0 = stablehlo.dot_general %h, %w, contracting_dims = [1] x [0] : (tensor<8x16xf32>, tensor<16x16xf32>) -> tensor<8x16xf32>
    %1 = stablehlo.reshape %0 : (tensor<8x16xf32>) -> tensor<8x4x4xf32>
    %2 = stablehlo.multiply %1, %cos : tensor<8x4x4xf32>
    %3 = stablehlo.reshape %2 : (tensor<8x4x4xf32>) -> tensor<8x16xf32>
    %4 = stablehlo.add %h, %3 : tensor<8x16xf32>
    return %4 : tensor<8x16xf32>
  }
  func.func @main(%x: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}, %w0: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}, %w1: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"model"}]>}, %cos: tensor<8x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}) -> tensor<8x16xf32> {
    %0 = func.call @layer(%x, %w0, %cos) : (tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x4x4xf32>) -> tensor<8x16xf32>
    %1 = func.call @layer(%0, %w1, %cos) : (tensor<8x16xf32>, tensor<16x16xf32>, tensor<8x4x4xf32>) -> tensor<8x16xf32>
    return %1 : tensor<8x16xf32>
  }
}
