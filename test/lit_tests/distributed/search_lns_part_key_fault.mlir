// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-rollouts=40 part-cache=check force-part-key-fault=kernel" --verify-diagnostics %s -o /dev/null
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-search-strategies="search-rollouts=40 part-cache=check force-part-key-fault=edge" --verify-diagnostics %s -o /dev/null
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=m" --distributed-search-strategies="search-rollouts=40 part-cache=on force-part-key-fault=kernel" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DETAIL

// A part-cache=check difference fails the search with an error naming the op
// and what differs. The debug-only force-part-key-fault leaves one axis out of
// every key of one op kind, so a hit may be stale: the kernels' on the first
// RUN line, the edges' on the second.

// Under part-cache=on the candidate log reads each record's parts through
// detail(), which compares its fresh reads with the cores read() returned, so
// a stale kernel core fails the search there too.
// DETAIL: error: distributed-search-strategies: part-cache: the core of the op at {{.*}} differs from its detail read: canonical slots: core {{.*}}, fresh

// expected-error-re @+1 {{distributed-search-strategies: {{.*}}part-cache=check: the cached part of the op at {{.*}} differs from a fresh read (leaf: cached, bound: fresh): {{.*}}}}
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<256x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<64x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<256x2xf32>, tensor<2x256xf32>) -> tensor<256x256xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<64x2xf32>, tensor<2x64xf32>) -> tensor<64x64xf32>
    return %0, %1 : tensor<256x256xf32>, tensor<64x64xf32>
  }
}
