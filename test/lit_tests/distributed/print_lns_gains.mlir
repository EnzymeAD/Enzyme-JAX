// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3;2 binding=2,0 gains=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LINKS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=3;2 binding=2,0 gains=true remove=3@0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REMOVED
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=3 gains=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_BINDING
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=0,1 binding=0 gains=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ILLEGAL_PLAN
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=3;2 binding=2,0 gains=true remove=0@0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REMOVE_UNSHARDED
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=3;2 binding=2,0 gains=true remove=3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REMOVE_MALFORMED
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e10, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --distributed-print-plan-digits="plan=3;2 binding=2,0 gains=true remove=3@0,3@0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REMOVE_REPEATED

// The plan search's estimate of what sharding one more digit of a draft gains
// (lns::GainEstimator). Each RUN line is one case, named by its check prefix.
// The program is print_lns_fixes.mlir's: sharding axis 0 (the reduced
// dimension) makes the reduce all-reduce 4096 B, which the decomposer prices
// as a 5000 ns launch and one 1000 ns round. Axis 0 conflicts with axis 1
// only. The mesh has three link classes: mesh digit 0 at 1 B/ns, mesh digit 1
// at 10 B/ns (also the median link) and mesh digit 2 at 100 B/ns.

// links: the draft keeps group 0 {3} on the fast mesh digit 2 and group 1 {2}
// on the slow mesh digit 0, its hints. Axis 0 may join either or start a new
// group, which has no hint and gets the median link. The all-reduce's one
// group takes its round and its 4096 B on the group's assumed link, so its
// time is 6000 + 4096 / bandwidth: 6040.96 ns fast, 6409.6 ns median and
// 10096 ns slow. Each gain is the reduce's critical saving, 0.001024 ns, less
// that time, so fast > new > slow. The regret is the best gain less the
// second best: -6040.96 - -6409.6 = 368.64.
// LINKS: remark: gains draft [2:{3} 2:{2}] hints [2 0] model
// LINKS-NEXT: 0:2 into 0: gain -6040.96 saved 0.001024 added 6040.96 model
// LINKS-NEXT: 0:2 into 1: gain -10096 saved 0.001024 added 10096 model
// LINKS-NEXT: 0:2 into new: gain -6409.6 saved 0.001024 added 6409.6 model
// LINKS-NEXT: 0:2 regret 368.64 best -6040.96 into 0{{$}}

// removed: taking out 3@0, group 0's only digit, deletes the group and its
// hint; the slow group, now group 0, keeps its hint, so axis 0 joining it
// still costs the slow link's 10096 ns. A digit with one legal group (axis 1,
// which conflicts with axis 2, only into a new group) has a regret equal to
// its best gain.
// REMOVED: remark: gains draft [2:{2}] hints [0] model
// REMOVED-NEXT: 0:2 into 0: gain -10096 saved 0.001024 added 10096 model
// REMOVED-NEXT: 0:2 into new: gain -6409.6 saved 0.001024 added 6409.6 model
// REMOVED: 1:2 regret [[BEST:[^ ]+]] best [[BEST]] into new{{$}}

// The print needs a binding, a legal plan, and sharded digits in `remove`.
// NO_BINDING: error: gains needs a plan and a binding
// ILLEGAL_PLAN: error: gains needs a legal plan
// REMOVE_UNSHARDED: error: remove's digit 0@0 is not sharded in the plan
// REMOVE_MALFORMED: error: can't parse remove's digit '3' (expected <axis>@<group>)
// REMOVE_REPEATED: error: remove names 3@0 twice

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
