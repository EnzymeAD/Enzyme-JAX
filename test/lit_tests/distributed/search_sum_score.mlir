// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=beam beam-size=100 dump-candidates dump-best" %s -o /dev/null 2> %t.stderr
// RUN: FileCheck %s < %t.stderr
// RUN: FileCheck %s --check-prefix=PARTS < %t.stderr
// RUN: FileCheck %s --check-prefix=BEST < %t.stderr

// A candidate's score is the negated sum of what its parts cost, which this
// fixture's parts make easy to derive by hand. The matmul contracts a
// dimension the program shards over a 2-device mesh, and its result is negated.
// A candidate that keeps the contraction distributed has two kernels (the
// matmul and the negate) and one edge collective (the all-reduce between
// them). The function result is annotated replicated, but under
// whole-program=true the best candidates leave it sharded.
//
// The mesh sets device_flops = 1e6 (F = 1e-3 FLOP/ns internally) and a memory
// bandwidth too high to matter, so a kernel's latency is its FLOPs / F, not
// rounded. The collective is a 2-way all-reduce of V bytes, which costs
// 5000 launch + 1000 round + round(V/50) ns at the default 50 bytes/ns
// (search_collective_cost_score.mlir). Every part runs once.
//
// Contraction sharded 2 ways (uid with a collective):
//   matmul, local 8x8 . 8x8:       2*8*8*8 = 1024 FLOP -> 1024000
//   negate, 8x8 (64 elements):                64 FLOP ->   64000
//   all-reduce of 8x8 f32 (256 B): 6000 + round(256/50) = 6005
//   score = -(1024000 + 64000 + 6005) = -1094005
// Nothing sharded across the contraction (matmul 8x16 . 16x8 on one device):
//   matmul 2*8*8*16 = 2048 FLOP -> 2048000, negate 64000, no collective
//   score = -2112000
// Candidates that shard only the output dimensions halve the matmul and the
// negate to 1024000 + 32000 = 1056000, with no collective: the best.

// The unsharded candidate.
// CHECK-DAG: // Search candidate (ok, score=-2.112000e+06):
// CHECK-DAG: // kernels: 2.112000e+06, collectives: 0.000000e+00
// The best candidates, and dump-best.
// The best candidate's dump prints the sums its score is made of, which the
// lowered IR does not show.
// BEST: // Best search candidate (ok, score=-1.056000e+06):
// BEST-NEXT: // uid={{[0-9]+}} parent_uid={{[0-9]+}}
// BEST-NEXT: // kernels: 1.056000e+06, collectives: 0.000000e+00
// CHECK-DAG: // Best search candidate (ok, score=-1.056000e+06):
// CHECK-DAG: // Search candidate (ok, score=-1.056000e+06):

// The candidate with the all-reduce, and the parts it was priced from, in
// program order: the all-reduce, then the matmul and the negate.
// PARTS: // Search candidate (ok, score=-1.094005e+06):
// PARTS-NEXT: // uid={{[0-9]+}} parent_uid={{[0-9]+}}
// PARTS-NEXT: // kernels: 1.088000e+06, collectives: 6.005000e+03
// PARTS: "cost": 6005,
// PARTS: "reduction: add",
// PARTS: "payload bytes: 256"
// PARTS: "stablehlo.dot_general"
// PARTS: "latency": 1024000,
// PARTS: "stablehlo.negate"
// PARTS: "latency": 64000,

module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(
      %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    %1 = stablehlo.negate %0 : tensor<8x8xf32>
    return %1 : tensor<8x8xf32>
  }
}
