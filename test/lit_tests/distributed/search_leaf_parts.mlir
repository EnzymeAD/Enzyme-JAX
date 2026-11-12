// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=testmod" --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1 check-parts=all" %s -o /dev/null
// RUN: cat $(grep -l '"identity_edges":\[0\]' %t.dir/testmod-*/Candidates/*/parts.json | head -1) | FileCheck %s --check-prefix=PARTS

// Every scored candidate's parts.json lists what the candidate is priced from,
// read from the search's decisions without lowering it: each kernel, with its
// canonical slots (the slot factors that its lowering depends on), its
// per-device operand and result shapes, and its latency, and each edge
// collective that moves data, with its normal form and cost. Edges that move
// nothing have no entry; `identity_edges` lists their positions among the
// program's edges. check-parts=all compares each candidate's parts with the
// parts read from its IR with the decisions applied, and fails the search on a
// difference, so these runs also show that the two readings agree.
//
// The checked candidate is the first one whose edge 0 is an identity. It is
// picked by content because the uids the search assigns can vary. In this
// fixture such a candidate (see search_candidate_summary_schedule.mlir)
// serializes the first dot_general's logical axis within a device and shards
// the second's across a physical axis with a 2-way all-reduce of one f32.
// - The first kernel's slots are `[L2]`: a serialized axis keeps its extent in
//   the per-device shapes (1x2 and 2x1 operands) and costs 4 flops, which the
//   mesh (1e15 flops/s) turns into 4e-6 ns.
// - The second kernel holds one mesh digit, whose half-sized operands are 1x1.
// - The all-reduce costs launch + round + round(4 bytes / bandwidth) =
//   5000 + 1000 + 0 = 6000 ns, as in search_candidate_summary_schedule.mlir.
// - The edge into the first kernel is an identity (position 0 of identity_edges),
//   so it has no collective entry.
// PARTS: "collectives":[{"cache":"{{hit|miss}}","cost":6000,"kind":"collective","location":"loc({{[^)]*}})","multiplicity":1,
// PARTS: "identity_edges":[0]
// PARTS: "latency":{{[0-9.]+}}e-06,"local_inputs":["tensor<1x2xf32>","tensor<2x1xf32>"],"local_outputs":["tensor<1x1xf32>"],"location":"loc({{[^)]*}})","multiplicity":1,"slots":"[L2]"}
// PARTS: "latency":{{[0-9.]+}}e-06,"local_inputs":["tensor<1x1xf32>","tensor<1x1xf32>"],"local_outputs":["tensor<1x1xf32>"],"location":"loc({{[^)]*}})","multiplicity":1,"slots":"[d0:2]"}

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %0, %1 : tensor<1x1xf32>, tensor<1x1xf32>
  }
}
