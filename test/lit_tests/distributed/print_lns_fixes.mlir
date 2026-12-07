// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;3 binding=0,1 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIX_CRITICAL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=0,1 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIX_SAME_PLAN
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,2;1,3 binding=0,1 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIX_CHAIN
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,3 binding=0 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIX_NEW_GROUP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e9, 1.0e11], axis_topologies = [\"switch\", \"ring\"], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,3 binding=0 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIX_NEW_GROUP_RING
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=0;3 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIX_NO_BINDING
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=0,1 binding=0 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIX_ILLEGAL_PLAN

// The Kempe exchanges the LNS's fix destroy ranks for a bound plan. Each RUN
// line is one case, named by its check prefix.
//
// The program's logical axes conflict in a path: axis 0 (the reduced
// dimension) with axis 1 (the reduce's result), and axis 1 with axis 2 (the
// added matrix's columns), but 0 and 2 never share a tensor. Axis 3 (the
// negated vector) conflicts with nothing else. Sharding axis 0 makes the
// reduce all-reduce 4 KiB, which the model times at 10097 ns on the slow link
// (mesh digit 0, 1 B/ns) and 6042 ns on the fast one (mesh digit 1); the
// other axes' communication is off the critical path. Model times of changed
// plans are rollout=true's `model time` for that plan and binding.

// fix_critical: axis 0 is critical and sits in the slow group. Moving it into
// the fast group (a chain of one, emptying its own group) gives the model
// 6042 ns, a score of 10097.1 - 6042 = 4055.
// FIX_CRITICAL: remark: fixes model 10097.1
// FIX_CRITICAL-NEXT: 4055.04 chain 1: [2:{0,3}] binding [1]{{$}}

// fix_same_plan: axes 0 and 1 conflict, so every exchange of {0} (slow) and
// {1} (fast) swaps the two groups whole. Putting axis 0 on the fast link would
// gain, but it gives back the parent's plan, which the binding walk covers, so
// nothing is listed.
// FIX_SAME_PLAN: remark: fixes model 8048.53
// FIX_SAME_PLAN-NOT: chain

// fix_chain: groups {0,2} (slow) and {1,3} (fast). Sending axis 0 to the fast
// group drags axis 1 back (they conflict), which drags axis 2 along (it
// conflicts with 1): the chain moves all three. The changed plan's model is
// 6020.74 ns at [0 1], a score of 8048.26 - 6020.74 = 2027.52.
// FIX_CHAIN: remark: fixes model 8048.26
// FIX_CHAIN: 2027.52 chain 3: [2:{1} 2:{0,2,3}] binding [0 1]{{$}}

// fix_new_group: three link classes, slow, medium and fast on mesh digits 0, 1
// and 2, and one group {0,3} on the slow one. Axis 0 moved to a new group
// tries the free digits 1 (model 6411 ns) and 2 (6042 ns) and takes the
// fastest, though it is not the lowest-numbered free digit.
// FIX_NEW_GROUP: remark: fixes model 10097.1
// FIX_NEW_GROUP: 4055.04 chain 1: [2:{3} 2:{0}] binding [0 2]{{$}}

// fix_new_group_ring: the slow switch digit 0, then a ring of 4 at 100 B/ns
// whose digits 1 (stride 2) and 2 (stride 1) are swap classes of their own,
// with the group {0,3} on digit 0. Axis 0 moved to a new group tries both
// free ring digits and takes digit 2, whose pair steps cross one link where
// digit 1's cross two.
// FIX_NEW_GROUP_RING: remark: fixes model 10097.1
// FIX_NEW_GROUP_RING: chain 1: [2:{3} 2:{0}] binding [0 2]{{$}}

// fix_no_binding, fix_illegal_plan: the print needs a binding and a legal plan.
// FIX_NO_BINDING: error: fixes needs a plan and a binding
// FIX_ILLEGAL_PLAN: error: fixes needs a legal plan

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg1: tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg2: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
      -> (tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %0 = stablehlo.reduce(%arg0 init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<2x1024xf32>, tensor<f32>) -> tensor<1024xf32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [0] : (tensor<1024xf32>) -> tensor<1024x1024xf32>
    %2 = stablehlo.add %1, %arg1 : tensor<1024x1024xf32>
    %3 = stablehlo.negate %arg2 : tensor<2xf32>
    return %2, %3 : tensor<1024x1024xf32>, tensor<2xf32>
  }
}
