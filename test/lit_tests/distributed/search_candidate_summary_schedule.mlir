// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=testmod" --distributed-search-strategies="search-rollouts=20 search-seed=1 check-parts=all" %s -o /dev/null
// RUN: test $(find %t.dir/testmod-*/Candidates -mindepth 1 -maxdepth 1 | wc -l) -gt 1
// RUN: test $(find %t.dir/testmod-*/Candidates -mindepth 1 -maxdepth 1 | wc -l) -eq $(find %t.dir/testmod-*/Candidates -name info.json | wc -l)
// RUN: test $(find %t.dir/testmod-*/Candidates -mindepth 1 -maxdepth 1 | wc -l) -eq $(find %t.dir/testmod-*/Candidates -name parts.json | wc -l)
// RUN: cat $(dirname $(grep -l '"collectives":\[\]' %t.dir/testmod-*/Candidates/*/parts.json | head -1))/info.json | FileCheck %s --check-prefix=LOCALINFO
// RUN: cat $(dirname $(grep -l '"collectives":\[\]' %t.dir/testmod-*/Candidates/*/parts.json | head -1))/parts.json | FileCheck %s --check-prefix=LOCALPARTS
// RUN: cat $(dirname $(grep -l '"collectives":\[{' %t.dir/testmod-*/Candidates/*/parts.json | xargs grep -L '"kind":"collective".*"kind":"collective"' | head -1))/info.json | FileCheck %s --check-prefix=COLLINFO
// RUN: cat $(dirname $(grep -l '"collectives":\[{' %t.dir/testmod-*/Candidates/*/parts.json | xargs grep -L '"kind":"collective".*"kind":"collective"' | head -1))/parts.json | FileCheck %s --check-prefix=COLLPARTS

// The search runs with check-parts=all, which fails it if any candidate's
// parts read from the search's decisions differ from the parts read from its
// IR with the decisions applied (see search_leaf_parts.mlir).

// This module is the tiny 2-logical-axis fixture also used by
// search_logging_axis_tags.mlir. Its few plans are all met within the budget.
// The uids the search assigns can vary, so plans are selected by the
// collectives their parts.json lists.

// Every plan evaluated gets its own Candidates/<uid>/ directory with both
// files, not only the winner. The shell tests above check that the directory,
// info.json and parts.json counts agree.

// A plan with no communication: both logical axes are bound to a
// device_local_axis factor, so both of the program's 2 edges are identities
// and there are 0 collectives. Its two dot_generals are 1x2 . 2x1, flops=4
// bytes=20 each (ComputeCost.cpp); at the mesh's device_flops=1e15/
// device_mem_bandwidth=1e18 (SI, so F=1e6 FLOP/ns, M=1e9 bytes/ns
// internally), each takes 4/1e6 = 4e-06 ns, 8e-06 ns in all: the sum of the
// plan's part prices, summary.total_time. The doubles are matched to six
// digits, as the printed tail of a sum is noise.
// LOCALINFO: {"axis_bindings":[{"logging_id":1,"physical_factors":["!axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>"]},{"logging_id":2,"physical_factors":["!axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>"]}],
// LOCALINFO-SAME: "priced_ok":true,
// LOCALINFO-SAME: "summary":{"communication_time":0,"compute_time":{{(7\.99999[0-9]*|8\.0+)}}e-06,"rollout_time":{{[0-9.e+-]+}},"total_time":{{(7\.99999[0-9]*|8\.0+)}}e-06}

// Both edges are identities and are omitted from the collectives, and the two
// dot_generals are kernels, each priced 4e-06 ns.
// LOCALPARTS: {"collectives":[],"identity_edges":[0,1],"kernels":[{"body_ops":["stablehlo.dot_general"],
// LOCALPARTS-SAME: "latency":{{(3\.99999[0-9]*|4\.0+)}}e-06,
// LOCALPARTS-SAME: "latency":{{(3\.99999[0-9]*|4\.0+)}}e-06,

// A plan with one collective: one logical axis is serialized within a
// device and the other is sharded across the physical mesh (bound to a
// physical_comm_axis factor), matching the real communication it ships. The
// sharded contraction's 2-way all-reduce of a single f32 (4 bytes) costs the
// default launchLatency + roundLatency + round(4/bandwidth) = 5000 + 1000 + 0
// = 6000ns, which dominates the compute.
// COLLINFO: {"axis_bindings":[
// COLLINFO-DAG: "!axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>"
// COLLINFO-DAG: "!axis.axis_factor<!distributed.physical_comm_axis<
// COLLINFO: "priced_ok":true,
// COLLINFO-SAME: "summary":{"communication_time":6000,"compute_time":{{[0-9.e+-]+}},"rollout_time":{{[0-9.e+-]+}},"total_time":{{[0-9.e+-]+}}}

// COLLPARTS: {"collectives":[{"cache":"{{hit|miss}}","cost":6000,"kind":"collective",
// COLLPARTS-SAME: "multiplicity":1,"normal_form":[
// COLLPARTS-SAME: => all-reduce
// COLLPARTS-SAME: "reduction: add","payload bytes: 4"]}],"identity_edges":[{{[01]}}],"kernels":[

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
