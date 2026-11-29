// RUN: enzymexlamlir-opt --convert-main-to-distributed-function %s | FileCheck %s --check-prefix=CONVERT
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --distributed-search-strategies="search-rollouts=10 search-seed=1" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline --distributed-to-stablehlo %s -o %t 2>%t.err
// RUN: FileCheck %s --check-prefix=EXPORT --input-file=%t

// A main with no sharding annotations computes its result inline. Its output
// contract is derived from the result's producer, and the body must name those
// contract axes, as a call's result cast does, so the search places them on
// the mesh together with the kernel that computes the result.

// The yielded value passes through an anchor naming the output contract axes.
// CONVERT-LABEL: "distributed.DistributedFunction"
// CONVERT: %[[ANCHORED:.*]] = distributed.AnchorPartitioning %{{.*}} axes (%{{.*}} : !axis.factor_group<16>, %{{.*}} : !axis.factor_group<16>)
// CONVERT-NEXT: distributed.DistributedYield (%[[ANCHORED]] :

// No-crash reproducer: the contract axes must not share a mesh factor, or the
// export asserts. The winner may well be replicated; the check is that the
// export completes with a well-formed result sharding.
// EXPORT-LABEL: func.func @main(
// EXPORT-SAME: -> (tensor<16x16xcomplex<f32>> {mhlo.sharding = "{
// EXPORT: func.func private @main_per_device
module {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 1.0e10], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 1.0e-6, device_flops = 1.0e12, device_mem_bandwidth = 1.0e11}
  func.func @main(%a: tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>> {
    %0 = stablehlo.fft %a, type = FFT, length = [16, 16] : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
    return %0 : tensor<16x16xcomplex<f32>>
  }
}
