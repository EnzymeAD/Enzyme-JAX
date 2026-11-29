// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=testmod" --distributed-search-strategies="search-rollouts=20 search-seed=1 check-parts=all" %s -o /dev/null 2>/dev/null
// RUN: uid=$(sed -n 's/.*"best_candidate_uid":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json) && cat %t.dir/testmod-*/Candidates/$uid/info.json > %t.winner.json && cat %t.dir/testmod-*/Candidates/$uid/parts.json > %t.parts.json
// RUN: FileCheck %s --check-prefix=WINNER < %t.winner.json
// RUN: grep -o '"kind":"kernel","latency":[^{}]*"multiplicity":[0-9]*' %t.parts.json | awk '{match($0, /"latency":[0-9.e+-]+/); l = substr($0, RSTART + 10, RLENGTH - 10); match($0, /"multiplicity":[0-9]+/); m = substr($0, RSTART + 15, RLENGTH - 15); sum += l * m} END {print sum + 0}' > %t.kernel_sum
// RUN: awk -v kernels=$(cat %t.kernel_sum) -v summary=$(sed -n 's/.*"compute_time":\([0-9.e+-]*\),.*/\1/p' %t.winner.json) 'BEGIN {d = kernels - summary; if (d < 0) d = -d; print (kernels > 0 && d <= 1e-6 * kernels ? "SUM_OK" : "SUM_BAD")}' | FileCheck %s --check-prefix=SUM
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
//   - the winner's summary compute_time equals the sum over its kernels of
//     latency times multiplicity, computed from parts.json by the awk RUN lines
//     (checked by SUM). Each shared-callee kernel contributes once per call path;
//   - the compute time is nonzero (WINNER), so the callee's compute is included.
// SUM: SUM_OK
// WINNER: "summary":{"communication_time":{{[0-9.e+-]+}},"compute_time":{{[1-9][0-9.e+-]*}},"rollout_time":{{[0-9.e+-]+}},"total_time":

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
