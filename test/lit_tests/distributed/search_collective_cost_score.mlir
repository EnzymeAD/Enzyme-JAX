// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=beam max-decision-extent=2 beam-size=100 dump-candidates dump-best" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=beam max-decision-extent=2 beam-size=100 dump-candidates" %s -o /dev/null 2> %t.first
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=beam max-decision-extent=2 beam-size=100 dump-candidates" %s -o /dev/null 2> %t.second
// RUN: diff %t.first %t.second

// The search scores a candidate by the negated sum of the prices of its parts:
// each kernel's latency and each edge collective's planned duration, times how
// many times it runs. The scores are deterministic and can be checked by hand.
// This matmul contracts a dimension that can be sharded up to 4 ways; a
// candidate that keeps the contraction distributed needs an all-reduce of the
// (partial) 64x64 result, and one that shards only non-contracting dimensions
// needs none. Every part here runs once.
//
// The mesh sets only device_flops = 1e15 and device_mem_bandwidth = 1e18 (SI,
// so F = 1e6 FLOP/ns, M = 1e9 bytes/ns internally: MeshCostMetadata.cpp
// divides every rate attribute by 1e9), leaving axis_bandwidths/
// axis_latencies/launch_latency at MeshCostParams's defaults: bandwidth = 50
// bytes/ns, round latency = 1000ns, launch latency = 5000ns.
//
// A dot_general's roofline time is max(flops/F, bytes/M) (ComputeCost.cpp);
// at this shape bytes/M is negligible next to flops/F, so the kernel's latency
// is 2*M*N*K/F ns, not rounded (it is rounded only where the schedule
// simulation takes an event duration):
//
//   - unsharded 64x128 . 128x64:             2*64*64*128/1e6 = 1.048576
//   - contracting unsharded, one output dim  2*64*32*128/1e6 = 0.524288
//     halved (e.g. 64x32 or 32x64)
//   - fully 4-way sharded, any dim split     2*64*16*128/1e6 = 0.262144
//     (e.g. 64x16, 16x64, or 32x32)
//
// A 2-way all-reduce of V bytes costs launchLatency + roundLatency*rounds +
// round(V/bandwidth); for a 2-way group recursiveDoubling (1 round) beats
// halvingDoubling (2 rounds), so duration = 5000 + 1000 + round(V/50) =
// 6000 + round(V/50):
//
//   - contracting halved to 64, one output dim also halved (2048-elem,
//     8192-byte partial tile): 6000 + round(8192/50) = 6000 + 164 = 6164,
//     plus the 0.262144 kernel: 6164.262144.
//   - contracting halved to 64, no other dim sharded (4096-elem, 16384-byte
//     partial tile): 6000 + round(16384/50) = 6000 + 328 = 6328, plus the
//     0.524288 kernel: 6328.524288.
//   - contracting sharded 4 ways: the physical axis's <2,2> x <2,1> factor
//     decomposition makes this two sequential 2-way all-reduces of the full
//     16384-byte tile rather than one 4-way primitive, so its cost is twice a
//     single hop: 2 * 6328 = 12656, plus the 0.262144 kernel: 12656.262144.
//
// Several collective-free candidates (splitting the output 4 ways in
// different dimension combinations) tie for the best score, -0.262144. A sum
// has no overlap to credit, so two independent parts add.

// Candidates with no collective.
// CHECK-DAG: // Search candidate (ok, score=-1.048576e+00):
// CHECK-DAG: // Search candidate (ok, score=-5.242880e-01):
// CHECK-DAG: // Search candidate (ok, score=-2.621440e-01):
// CHECK-DAG: // kernels: 1.048576e+00, collectives: 0.000000e+00
// CHECK-DAG: // kernels: 5.242880e-01, collectives: 0.000000e+00
// CHECK-DAG: // kernels: 2.621440e-01, collectives: 0.000000e+00
// A 2-way all-reduce of the 8192-byte 32x64 partial tile: 6164.
// CHECK-DAG: // Search candidate (ok, score=-6.164262e+03):
// CHECK-DAG: // kernels: 2.621440e-01, collectives: 6.164000e+03
// A 2-way all-reduce of the 16384-byte 64x64 partial tile: 6328.
// CHECK-DAG: // Search candidate (ok, score=-6.328524e+03):
// CHECK-DAG: // kernels: 5.242880e-01, collectives: 6.328000e+03
// The 4-way contracting split: two sequential 2-way all-reduces, 2 * 6328.
// CHECK-DAG: // Search candidate (ok, score=-1.265626e+04):
// CHECK-DAG: // kernels: 2.621440e-01, collectives: 1.265600e+04
// The best candidates need no collective and shard the compute four ways.
// CHECK-DAG: // Best search candidate (ok, score=-2.621440e-01):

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
