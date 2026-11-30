// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3;2 binding=2,0 gains=true repair=greedy" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GREEDY
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=3;2 binding=2,0 repair=random" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_REPAIR
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=3;2 binding=2,0 repair=pressure" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_CAPACITY
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=3 repair=greedy" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_BINDING
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=0,1 binding=0 repair=regret" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ILLEGAL_PLAN

// The plan search's greedy repair (lns::greedyRepair), step by step, on
// print_lns_gains.mlir's LINKS input and draft: group 0 {3} on the fast mesh
// digit 2 and group 1 {2} on the slow mesh digit 0. The same run prints the
// draft's gains, which print_lns_gains.mlir checks.

// greedy: the first add is the draft's largest gain. Axis 1's 0.264219 (into
// group 0 or a new group, the lower group winning the tie) beats axis 2's
// 0.263193, axis 3 has no legal group and axis 0's all-reduce makes every
// group's gain negative. Every later add gains too, and the repair stops on a
// best gain that is not positive: once the mesh's three groups are in use,
// only axis 0 can still join one, and its all-reduce costs more than it saves.
// GREEDY: 1:2 into 0: gain [[FIRST:[^ ]+]] saved
// GREEDY: remark: repair greedy draft [2:{3} 2:{2}]
// GREEDY-NEXT: add 1:2 into 0: gain [[FIRST]]{{$}}
// GREEDY-NOT: gain -
// GREEDY-NOT: gain 0{{$}}
// GREEDY: stop: best -{{[0-9.e+]+$}}
// GREEDY-NEXT: plan [

// The print runs the greedy, regret or pressure repair only, on a legal bound
// plan, the pressure repair under a capacity.
// UNKNOWN_REPAIR: error: unknown repair 'random' (known: greedy, regret, pressure)
// NO_BINDING: error: repair needs a plan and a binding
// ILLEGAL_PLAN: error: repair needs a legal plan
// NO_CAPACITY: error: repair=pressure needs a capacity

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
