// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" --verify-diagnostics %s -o /dev/null
// RUN: grep -v expected- %s | not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" - -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOUD
// RUN: grep -v expected- %s | enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1 fail-on-bad-candidate=false" - 2>&1 >/dev/null | FileCheck %s --check-prefix=OPTOUT

// By default the first candidate that fails ends the search. An error names
// the candidate and the part that can't be priced, and is followed by one error
// saying the search fails outright. The first two runs leave op printing on;
// the second checks that the candidate error carries no attached op dump, which
// would otherwise print the whole module. The runs that strip the expected-*
// lines do so because enzymexlamlir-opt checks them even without
// -verify-diagnostics.
//
// With fail-on-bad-candidate=false the search instead scores such a candidate
// -infinity, finishes on one that is priced, and reports how many failed.
//
// The reduction body (subtract) is not a recognized associative operation, so
// a candidate that shards the reduced dimension cannot plan its all-reduce.

// expected-error@+2 {{can't be planned: }}
// expected-error@+1 {{failing outright because fail-on-bad-candidate is set and search candidate uid=}}
module {
  sdy.mesh @mesh = <["data"=2, "model"=2]>
  func.func @main(%x: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"data", "model"}, {}]>}) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %r = stablehlo.reduce(%x init: %zero) across dimensions = [0] : (tensor<16x8xf32>, tensor<f32>) -> tensor<8xf32>
      reducer(%a: tensor<f32>, %b: tensor<f32>) {
        %s = stablehlo.subtract %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
      }
    return %r : tensor<8xf32>
  }
}

// OPTOUT: remark: distributed-search-strategies: {{[0-9]+}} of {{[0-9]+}} scored candidates failed (a part that can't be priced)
// OPTOUT-NOT: failing outright
// OPTOUT-NOT: no viable candidate

// LOUD: error: distributed-search-strategies: search candidate uid={{[0-9]+}}: collective at {{.*}} can't be planned: {{.*}}isn't a known associative reduction
// LOUD: error: distributed-search-strategies: failing outright because fail-on-bad-candidate is set and search candidate uid={{[0-9]+}} failed; rerun with dump-candidates or --set-distributed-logging=root=<dir> to get its parts
// LOUD-NOT: see current operation
