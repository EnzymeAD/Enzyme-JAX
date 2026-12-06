// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], device_flops = 1.0e12, device_mem_bandwidth = 1.0e15}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true kernel-order=source" --cse --canonicalize --distributed-print-plan-digits="plan=2:1,4 binding=0 rollout=true" %s -o - 2>/dev/null | FileCheck %s --check-prefix=LIST
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], device_flops = 1.0e12, device_mem_bandwidth = 1.0e15}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true kernel-order=source" --cse --canonicalize --distributed-print-plan-digits="plan=2:1,4 binding=0 rollout=true schedule-rollout=true schedule-write=true" %s -o %t.mlir 2>&1 | FileCheck %s --check-prefix=REPORT
// RUN: FileCheck %s --check-prefix=WRITE < %t.mlir
// RUN: enzymexlamlir-opt --distributed-check-order %t.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=IN_ORDER
// RUN: sed -e 's/distributed.order = 2 :/distributed.order = X :/' -e 's/distributed.order = 3 :/distributed.order = 2 :/' -e 's/distributed.order = X :/distributed.order = 3 :/' %t.mlir > %t.swapped.mlir
// RUN: not enzymexlamlir-opt --distributed-check-order %t.swapped.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=OUT_OF_ORDER
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], device_flops = 1.0e12, device_mem_bandwidth = 1.0e15}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true kernel-order=source" --cse --canonicalize --distributed-search-strategies="search-rollouts=10 tag-order=true" --distributed-search-lowering-pipeline=check-order=true %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PIPELINE
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], device_flops = 1.0e12, device_mem_bandwidth = 1.0e15}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true kernel-order=source" --cse --canonicalize --distributed-print-plan-digits="plan=2:1,4 binding=0 rollout=true schedule-write=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEEDS
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], device_flops = 1.0e12, device_mem_bandwidth = 1.0e15}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true kernel-order=source" --cse --canonicalize --distributed-print-plan-digits="plan=2:1,4 binding=0 rollout=true schedule-rollout=true schedule-write=true chunks=true chunks-write=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COMBINED
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], device_flops = 1.0e12, device_mem_bandwidth = 1.0e15}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true kernel-order=source" --cse --canonicalize --distributed-search-strategies="schedule-winner=false chunks=off tag-order=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TAG_NEEDS

// Two dots contracting over one mesh digit, so their all-reduces share a
// link: dot0's is long and read only at the end, dot1's short and read by the
// exponential; an independent large dot comes last. In list order dot0's
// all-reduce goes first and the exponential waits behind it.

// List order: each all-reduce right after its dot, the exponential before the
// large dot.
// LIST: %[[DOT0:[0-9]+]] = distributed.DistributedKernel
// LIST: tensor<256x512xf32>
// LIST: distributed.Collective %[[DOT0]]
// LIST: tensor<16x512xf32>
// LIST: stablehlo.exponential
// LIST: tensor<1024x1024xf32>

// The schedule holds dot0's all-reduce until dot1 has run and runs the large
// dot in the exponential's wait.
// REPORT: holds [{{[0-9]+}} after {{[0-9]+}}: {{[0-9]+}}]

// Written: dot0's all-reduce follows dot1 and dot1's own all-reduce, released
// with it; the large dot comes before the exponential; the kernels and
// collectives are numbered in their new order.
// WRITE: %[[DOT0:[0-9]+]] = distributed.DistributedKernel
// WRITE: tensor<256x512xf32>
// WRITE: distributed.order = 0
// WRITE: %[[DOT1:[0-9]+]] = distributed.DistributedKernel
// WRITE: tensor<16x512xf32>
// WRITE: distributed.order = 1
// WRITE: distributed.Collective %[[DOT1]]
// WRITE: distributed.order = 2
// WRITE: distributed.Collective %[[DOT0]]
// WRITE: distributed.order = 3
// WRITE: tensor<1024x1024xf32>
// WRITE: stablehlo.exponential

// The check passes on the order written, and fails where two places are
// swapped.
// IN_ORDER: remark: check-order: 7 tagged ops in order
// OUT_OF_ORDER: error: distributed-check-order: at place 2 of its body's order, after place 3

// Through the search and its lowering the numbered ops keep their order up to
// kernel inlining.
// PIPELINE: remark: check-order: {{[1-9][0-9]*}} tagged ops in order

// schedule-write writes the schedule schedule-rollout makes, apart from chunk
// runs planned on list order; tag-order numbers the order schedule-winner
// writes.
// NEEDS: error: schedule-write needs schedule-rollout
// COMBINED: error: schedule-write and chunks-write can't be combined
// TAG_NEEDS: error: distributed-search-strategies: tag-order needs schedule-winner

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<256x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<512x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<16x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg3: tensor<512x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg4: tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg5: tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
      -> (tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<256x512xf32>, tensor<512x256xf32>) -> tensor<256x256xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] : (tensor<16x512xf32>, tensor<512x16xf32>) -> tensor<16x16xf32>
    %2 = stablehlo.exponential %1 : tensor<16x16xf32>
    %3 = stablehlo.dot_general %arg4, %arg5, contracting_dims = [1] x [0] : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    return %0, %2, %3 : tensor<256x256xf32>, tensor<16x16xf32>, tensor<1024x1024xf32>
  }
}
