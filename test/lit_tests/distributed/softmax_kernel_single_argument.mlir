// RUN: rm -rf %t.dir %t.search && mkdir -p %t.dir %t.search
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh1 device_target \"cpu\" axes [!distributed.physical_comm_axis<1, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e11}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" --distributed-search-lowering-pipeline="dump-kernel-modules-to=%t.dir" %s -o /dev/null
// RUN: cat %t.dir/*.mlir | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh1 device_target \"cpu\" axes [!distributed.physical_comm_axis<1, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e11}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1 dump-kernel-modules-to=%t.search" %s -o /dev/null
// RUN: cat %t.search/*.mlir | FileCheck %s --check-prefix=SEARCH

// The search's own dump-kernel-modules-to writes each distinct kernel it lowers
// to price a candidate, once, on the cache miss: here the kernels of the
// candidates' clusterings, including the reduction and the exponential side of
// the softmax.
// SEARCH-DAG: stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.maximum
// SEARCH-DAG: stablehlo.exponential

// The softmax kernel reads its input twice (max and subtract). Those reads
// are one kernel argument, so a fused softmax matcher sees a single value.
// CHECK: func.func @kernel(%arg0: tensor<1x4096xf32>) -> tensor<1x4096xf32>
// CHECK: stablehlo.reduce(%arg0
// CHECK: stablehlo.subtract %arg0
module {
  func.func @main(%x: tensor<1x4096xf32>) -> tensor<1x4096xf32> {
    %ninf = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %m = stablehlo.reduce(%x init: %ninf) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4096xf32>, tensor<f32>) -> tensor<1xf32>
    %mb = stablehlo.broadcast_in_dim %m, dims = [0] : (tensor<1xf32>) -> tensor<1x4096xf32>
    %s = stablehlo.subtract %x, %mb : tensor<1x4096xf32>
    %e = stablehlo.exponential %s : tensor<1x4096xf32>
    %sum = stablehlo.reduce(%e init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<1x4096xf32>, tensor<f32>) -> tensor<1xf32>
    %sb = stablehlo.broadcast_in_dim %sum, dims = [0] : (tensor<1xf32>) -> tensor<1x4096xf32>
    %r = stablehlo.divide %e, %sb : tensor<1x4096xf32>
    return %r : tensor<1x4096xf32>
  }
}
