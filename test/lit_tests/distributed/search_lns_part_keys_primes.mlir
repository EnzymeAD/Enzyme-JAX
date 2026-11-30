// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh6 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 3>, !distributed.physical_comm_axis<3, 1>] {axis_bandwidths = [1.0e9, 1.0e10], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=m" --verify-each --distributed-search-strategies="search-rollouts=40 search-moves=300 part-cache=check" %s -o /dev/null
// RUN: cat %t.dir/m-*/Main/info.json | FileCheck %s

// part-cache=check on a mesh of a prime-2 and a prime-3 physical axis, where
// the dots' contracting axes have extent 6: a plan may bind such an axis's
// prime-2 digit, its prime-3 digit or both, which give one kernel the same
// digit counts and different canonical slots. Every hit agrees with a fresh
// read, and kernels hit.
// CHECK: "part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[0-9]+}},"misses":{{[0-9]+}}},"hits":{{[0-9]+}},"kernels":{"hits":{{[1-9][0-9]*}},
module {
  sdy.mesh @mesh = <["x"=2, "z"=3]>
  func.func @main(
      %arg0: tensor<64x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<6x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
      -> (tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<64x6xf32>, tensor<6x64xf32>) -> tensor<64x64xf32>
    %1 = stablehlo.add %0, %arg2 : tensor<64x64xf32>
    return %1 : tensor<64x64xf32>
  }
}
