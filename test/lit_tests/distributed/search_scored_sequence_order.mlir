// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=testmod" --distributed-search-strategies="search-strategy=mcts search-samples=8 search-seed=1" %s -o /dev/null 2>/dev/null
// RUN: find %t.dir/testmod-*/Candidates -name info.json | xargs grep -oh "\"scored_sequence\":[0-9]*" | cut -d: -f2 > %t.seqs
// RUN: find %t.dir/testmod-*/Candidates -name info.json | xargs grep -oh "\"scored_at_ms\":[0-9]*" | cut -d: -f2 > %t.times
// RUN: paste %t.seqs %t.times | sort -n -k1,1 > %t.pairs
// RUN: cut -f1 %t.pairs | awk -v scored=$(sed -n 's/.*"num_candidates_scored":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json) 'BEGIN {ok=1} {if ($1 != NR) ok=0} END {print (ok && NR == scored && NR > 1 ? "SEQ_OK" : "SEQ_BAD")}' | FileCheck %s --check-prefix=SEQ
// RUN: awk 'BEGIN {ok=1} {if ($2 < prev) ok=0; prev=$2} END {print (ok ? "TIME_OK" : "TIME_BAD")}' %t.pairs | FileCheck %s --check-prefix=TIME

// Every candidate's info.json records scored_sequence/scored_at_ms (see
// StrategyScorer::score, the single point every search strategy funnels
// through), so a convergence-vs-scoring-order curve can be reconstructed for
// any search strategy afterward.
//
// %t.pairs holds one "scored_sequence scored_at_ms" line per candidate,
// sorted numerically by scored_sequence. The SEQ check confirms the sorted
// scored_sequence column reads 1, 2, ..., N, where N > 1 is the
// num_candidates_scored of Main/info.json: a duplicate value or a gap breaks
// the run, so this confirms scored_sequence is a genuine permutation of 1..N.
// SEQ: SEQ_OK

// scored_at_ms must be non-decreasing once ordered by scored_sequence.
// TIME: TIME_OK

module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(
      %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg1: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
      -> (tensor<8x8xf32>) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    return %0 : tensor<8x8xf32>
  }
}
