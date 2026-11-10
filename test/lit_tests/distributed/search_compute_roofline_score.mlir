// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {device_flops = 1.0e10, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=beam max-decision-extent=2 beam-size=100 dump-candidates dump-best" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COMPUTE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e6], device_flops = 1.0e21, device_mem_bandwidth = 1.0e21}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=beam max-decision-extent=2 beam-size=100 dump-candidates dump-best" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NETWORK

// The mesh metadata sets the balance between compute and communication that
// the search optimizes. The matmul is the one of search_collective_cost_score
// (see that file for the roofline/collective cost formulas and the SI-to-ns
// conversion, MeshCostMetadata.cpp's /1e9). A candidate's score is the
// negated sum of its kernel's latency and its collective's duration (a
// kernel's latency is not rounded to whole nanoseconds).
//
// Compute-dominant mesh (COMPUTE prefix): slow devices (device_flops = 1e10,
// SI -> F = 10 FLOP/ns) and the default network. Compute per candidate is
// flops / 10:
//   unsharded            1048576 / 10 = 104857.6
//   two-way sharded       524288 / 10 =  52428.8
//   four-way sharded      262144 / 10 =  26214.4
// so sharding the compute pays for a collective. Candidates (collective costs
// as derived in search_collective_cost_score.mlir: 6164, 6328, or the
// two-hop 12656):
//   unsharded, no collective                       104857.6
//   two-way sharded, no collective                  52428.8
//   two-way sharded + 6328 all-reduce        52428.8 + 6328 = 58756.8
//   four-way sharded + 12656 all-reduce     26214.4 + 12656 = 38870.4
//   four-way sharded + 6164 all-reduce       26214.4 + 6164 = 32378.4
//   four-way sharded, no collective                  26214.4
// The unsharded candidate is the worst of the collective-free ones and loses
// to every sharded candidate, including ones that communicate. The best is
// still the collective-free four-way sharding, tied across every dimension
// combination that splits the output four ways.
//
// COMPUTE-DAG: // Search candidate (ok, score=-1.048576e+05):
// COMPUTE-DAG: // kernels: 1.048576e+05, collectives: 0.000000e+00
// COMPUTE-DAG: // Search candidate (ok, score=-5.242880e+04):
// COMPUTE-DAG: // kernels: 5.242880e+04, collectives: 0.000000e+00
// COMPUTE-DAG: // Search candidate (ok, score=-5.875680e+04):
// COMPUTE-DAG: // kernels: 5.242880e+04, collectives: 6.328000e+03
// COMPUTE-DAG: // Search candidate (ok, score=-3.887040e+04):
// COMPUTE-DAG: // kernels: 2.621440e+04, collectives: 1.265600e+04
// COMPUTE-DAG: // Search candidate (ok, score=-3.237840e+04):
// COMPUTE-DAG: // kernels: 2.621440e+04, collectives: 6.164000e+03
// COMPUTE-DAG: // Search candidate (ok, score=-2.621440e+04):
// COMPUTE-DAG: // kernels: 2.621440e+04, collectives: 0.000000e+00
// COMPUTE-DAG: // Best search candidate (ok, score=-2.621440e+04):
//
// Network-dominant mesh (NETWORK prefix): axis_bandwidths = 1e6 (SI) is a
// bandwidth of 0.001 bytes/ns internally, so a step moving V bytes in one
// round costs 6000 + V/0.001 (launchLatency + roundLatency + V/bandwidth),
// and compute at F = 1e12 FLOP/ns takes about a millionth of a nanosecond
// (unsharded 1048576/1e12 = 1.048576e-06, four-way sharded 2.62144e-07). At
// this tiny bandwidth the decomposer's cost-minimizing choice for the 4-way
// collective flips from the two-hop all-reduce pair (the COMPUTE case above,
// or search_collective_cost_score.mlir's mesh) to a
// reduce-scatter/all-reduce/all-gather chain of three quarter-payload
// (8192-byte) steps, since that minimizes total bytes moved rather than round
// count:
//   2-way all-reduce, 8192-byte tile:  6000 + 8192/0.001   =  8198000
//   2-way all-reduce, 16384-byte tile: 6000 + 16384/0.001  = 16390000
//   4-way, three 8192-byte steps:      3 * (6000 + 8192/0.001) = 24594000
// Every candidate with a collective is dominated by it, and the winner needs
// none (score -2.62144e-07, tied across every collective-free sharding).
//
// NETWORK-DAG: // Search candidate (ok, score=-8.198000e+06):
// NETWORK-DAG: // kernels: 2.621440e-07, collectives: 8.198000e+06
// NETWORK-DAG: // Search candidate (ok, score=-1.639000e+07):
// NETWORK-DAG: // kernels: 5.242880e-07, collectives: 1.639000e+07
// NETWORK-DAG: // Search candidate (ok, score=-2.459400e+07):
// NETWORK-DAG: // kernels: 2.621440e-07, collectives: 2.459400e+07
// NETWORK-DAG: // Best search candidate (ok, score=-2.621440e-07):

module {
  sdy.mesh @mesh = <["x"=4]>
  func.func @main(
      %arg0: tensor<64x128xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<128x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<64x128xf32>, tensor<128x64xf32>) -> tensor<64x64xf32>
    return %0 : tensor<64x64xf32>
  }
}
