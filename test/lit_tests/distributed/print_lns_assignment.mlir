// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], axis_latencies = [1.0e-5, 2.0e-6], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 unbound-events=true assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ONE_GROUP_FAST
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;4 unbound-events=true assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SWAP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], axis_latencies = [1.0e-6, 1.0e-5], device_flops = 1.0e15, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 unbound-events=true assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MEMORY_CLAMP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 unbound-events=true assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ALIKE_LINKS
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WITH_BINDING
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_PLAN
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,1 assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ILLEGAL

// A plan's starting assignment on print_lns_walk.mlir's two matmuls: logical
// axis 1 is the first dot's contracting axis, whose all-reduce moves 256 KiB,
// and axis 4 the second's, moving 16 KiB. Each all-reduce is one round, which
// its group is charged on each mesh digit at that digit's round latency (1000
// ns unless given), plus its bytes over the digit's bandwidth (1 B/ns on mesh
// digit 0 and 100 B/ns on mesh digit 1 when given) or, if slower, twice its
// bytes over the memory bandwidth. Each RUN line is one case, named by its
// check prefix.

// assignment_one_group_fast: mesh digit 0 slow in both bandwidth and round
// latency (10000 ns against 2000 ns). Charges 10000 + 262144 = 272144 and
// 2000 + 2621.44 = 4621.44, so the group starts on mesh digit 1, not
// first-fit's 0. The median read has rounds of 6000 ns, so the all-reduce's
// 11000 ns latency is the 5000 ns launch and one round; at a mesh digit's own
// latency it would not be.
// ONE_GROUP_FAST: shares [0: 1 rounds 262144 B]
// ONE_GROUP_FAST: remark: assignment solved, links differ, first-fit [0] binding [1]
// ONE_GROUP_FAST-NEXT: group 0 2:{1}: [0: 272144 1: 4621.44]

// assignment_swap: both axes, first-fit putting the heavy all-reduce on the
// slow mesh digit 0. Charges: group 0 1000 + 262144 = 263144 and 1000 +
// 2621.44 = 3621.44, group 1 1000 + 16384 = 17384 and 1000 + 163.84 =
// 1163.84. First-fit's sum is 264307.84 and the swap's 21005.44, so the
// groups swap.
// SWAP: remark: assignment solved, links differ, first-fit [0 1] binding [1 0]
// SWAP-NEXT: group 0 2:{1}: [0: 263144 1: 3621.44]
// SWAP-NEXT: group 1 2:{4}: [0: 17384 1: 1163.84]

// assignment_memory_clamp: memory at 1 B/ns, so the all-reduce's memory
// traffic, 2 * 262144 = 524288 ns, binds on both links. Mesh digit 0 has a
// hundredth of mesh digit 1's bandwidth but a tenth of its round latency
// (1000 ns against 10000 ns), so it wins: 1000 + 524288 = 525288 against
// 10000 + 524288 = 534288, apart by the latency term alone. Bandwidth alone
// would pick mesh digit 1.
// MEMORY_CLAMP: remark: assignment solved, links differ, first-fit [0] binding [0]
// MEMORY_CLAMP-NEXT: group 0 2:{1}: [0: 525288 1: 534288]

// assignment_alike_links: both links at the default 50 B/ns: equal charges,
// 1000 + 262144 / 50 = 6242.88, and the binding stays first-fit.
// ALIKE_LINKS: remark: assignment solved, links alike, first-fit [0] binding [0]
// ALIKE_LINKS-NEXT: group 0 2:{1}: [0: 6242.88 1: 6242.88]

// negative_assignment_with_binding: the assignment chooses the binding.
// WITH_BINDING: error: assignment needs a plan and no binding

// negative_assignment_no_plan: assignment without a plan.
// NO_PLAN: error: assignment needs a plan and no binding

// negative_assignment_illegal_plan: axes 0 and 1 conflict.
// ILLEGAL: error: assignment needs a legal plan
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
