// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2 binding=0 repair=greedy" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GREEDY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2 binding=0 repair=regret" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REGRET

// The greedy and the regret repairs (lns::greedyRepair, lns::regretRepair)
// part on a draft whose digit of largest gain has the smallest regret. Each
// RUN line is one case, named by its check prefix.
//
// Two independent negates, of 8192x512 (axes 0 and 1) and of 64x64 (axes 2
// and 3), with no communication: a kernel takes one nanosecond per 10^6
// elements (device_flops 1e15), and a digit's gain is the half of its kernel
// it saves. The draft is the plan {2} on mesh digit 0, the LINKS mesh of
// print_lns_gains.mlir:
//  - axes 0 and 1 may join group 0 or start a new group, saving half of the
//    unsharded large negate either way: 4194304 / 2 * 1e-6 = 2.09715 ns, with
//    a regret of 0;
//  - axes 2 and 3 conflict with group 0's axis 2, so each may only start a new
//    group, saving half of the halved small negate: 4096 / 4 * 1e-6 =
//    0.001024 ns, which is also its regret.

// greedy: the largest gain, axis 0 (lowest axis) into group 0 (lowest group).
// GREEDY: remark: repair greedy draft [2:{2}]
// GREEDY-NEXT: add 0:2 into 0: gain 2.09715{{$}}

// regret: the largest regret, 0.001024, tied between axes 2 and 3 on regret
// and gain, and broken toward the larger axis.
// REGRET: remark: repair regret draft [2:{2}]
// REGRET-NEXT: add 3:2 into new: gap 0.001024 gain 0.001024{{$}}

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<8192x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg1: tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
      -> (tensor<8192x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.negate %arg0 : tensor<8192x512xf32>
    %1 = stablehlo.negate %arg1 : tensor<64x64xf32>
    return %0, %1 : tensor<8192x512xf32>, tensor<64x64xf32>
  }
}
