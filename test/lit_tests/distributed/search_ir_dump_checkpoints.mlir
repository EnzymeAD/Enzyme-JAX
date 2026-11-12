// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=testmod" --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" --distributed-search-lowering-pipeline %s -o /dev/null
// RUN: ls %t.dir/testmod-*/Candidates/$(sed -n 's/.*"best_candidate_uid":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json)/ir | FileCheck %s --check-prefix=IRFILES
// RUN: ls %t.dir/testmod-*/Candidates/$(ls %t.dir/testmod-*/Candidates | grep -vx $(sed -n 's/.*"best_candidate_uid":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json) | head -1) | FileCheck %s --check-prefix=NONWINNER
// RUN: cat %t.dir/testmod-*/Candidates/$(sed -n 's/.*"best_candidate_uid":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json)/ir/01-before-kernel-costing.mlir | FileCheck %s --check-prefix=BEFORE
// RUN: cat %t.dir/testmod-*/Candidates/$(sed -n 's/.*"best_candidate_uid":\([0-9]*\).*/\1/p' %t.dir/testmod-*/Main/info.json)/ir/03-final.mlir | FileCheck %s --check-prefix=FINAL

// The search prices candidates without lowering them, so no candidate has IR
// checkpoints of its own. It stamps its winner's uid on the module it binds the
// winner's decisions onto, so the final lowering that follows (the second pass
// on the RUN line) writes the winner's checkpoints to Candidates/<uid>/ir.
//
// This module is the tiny 2-logical-axis fixture of
// search_candidate_summary_schedule.mlir. The winner is read from Main/info.json,
// and the non-winner checked is any other scored candidate.

// All three checkpoints exist, showing the dump pass fired at every call site
// of the winner's lowering, and nothing before the first.
// IRFILES-NOT: 00-
// IRFILES: 01-before-kernel-costing.mlir
// IRFILES-NEXT: 02-before-collectives.mlir
// IRFILES-NEXT: 03-final.mlir

// A candidate that didn't win is only logged, not lowered.
// NONWINNER: info.json
// NONWINNER-NEXT: parts.json
// NONWINNER-NOT: ir

// The first checkpoint still has the kernel, whose two independent
// dot_generals nothing communicates between.
// BEFORE: distributed.DistributedKernel
// BEFORE: stablehlo.dot_general
// BEFORE: stablehlo.dot_general

// The final checkpoint is dumped after the kernel is costed and inlined: each
// dot_general carries a positive distributed.latency, and the module records
// its collective count.
// FINAL: distributed.logging_num_collectives_before = {{[0-9]+}}
// FINAL-NOT: distributed.DistributedKernel
// FINAL: stablehlo.dot_general {{.*}}distributed.latency = {{[1-9][0-9.]*e[-+][0-9]+}}
// FINAL: stablehlo.dot_general {{.*}}distributed.latency = {{[1-9][0-9.]*e[-+][0-9]+}}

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
