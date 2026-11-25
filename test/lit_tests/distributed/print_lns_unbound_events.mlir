// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ONE-GROUP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [1.001e-6, 2.0e-6], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ROUNDED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.0e10, 1.0e11], axis_latencies = [1.0e-5, 2.0e-6], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ORDER-FREE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BOUND-FAST-FIRST
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.0e10, 1.0e11], axis_latencies = [1.0e-5, 2.0e-6], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BOUND-SLOW-FIRST
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=WITH-BINDING
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=NO-PLAN
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;0 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefix=ILLEGAL

// A plan's events before it has a binding, on two independent matmuls on a
// 2x2 mesh whose axes have different links. Logical axis 0 is the first
// dot_general's contracting axis, 1 the second's. Each RUN line is one case,
// named by its check prefix.

// unbound_one_group: the second dot's axis in one group, bound first-fit to
// mesh digit 0. The median of the two links is 75 B/ns and 6000 ns per round,
// so the all-reduce takes launch + one round, 4000 + 6000 ns, and its one
// share holds that round and the step's 4 bytes. Kernel events carry no
// shares.
// ONE-GROUP: remark: unbound events binding [0] median link: bandwidth 75 B/ns round latency 6000 ns
// ONE-GROUP-NEXT: event 0: kernel step 0
// ONE-GROUP-NEXT: event 1: kernel step 1
// ONE-GROUP-NEXT: event 2: all-reduce step 3 chain 0 latency 10000 ns volume [0:4] digits [0] after 1
// ONE-GROUP-NEXT: shares [0: 1 rounds 4 B]
// ONE-GROUP-NEXT: event 3: kernel step 4

// unbound_link_order_free: the same plan with the two axes' links swapped
// gives the same unbound list as ONE-GROUP's, as both have the same median
// link, while the bound plan's all-reduce takes the first axis's own link
// (2000 or 10000 ns per round).
// ORDER-FREE: remark: unbound events binding [0] median link: bandwidth 75 B/ns round latency 6000 ns
// ORDER-FREE: event 2: all-reduce step 3 chain 0 latency 10000 ns volume [0:4] digits [0] after 1
// ORDER-FREE-NEXT: shares [0: 1 rounds 4 B]
// BOUND-FAST-FIRST: remark: rollout time 6000 ns
// BOUND-SLOW-FIRST: remark: rollout time 14000 ns

// unbound_rounded_round_latency: round latencies of 1001 and 2000 ns have a
// median of 1500.5 ns, which the parts are priced at rounded to whole
// nanoseconds, so the header, the step and its one round all read 1501 ns.
// ROUNDED: remark: unbound events binding [0] median link: bandwidth 75 B/ns round latency 1501 ns
// ROUNDED: event 2: all-reduce step 3 chain 0 latency 5501 ns volume [0:4] digits [0] after 1
// ROUNDED-NEXT: shares [0: 1 rounds 4 B]

// negative_unbound_with_binding: the unbound list is the first-fit binding's,
// so a given binding is an option error.
// WITH-BINDING: error: unbound-events needs a plan and no binding

// negative_unbound_without_plan: `unbound-events` without `plan` is an option
// error.
// NO-PLAN: error: unbound-events needs a plan and no binding

// negative_unbound_illegal_plan: logical axis 0 has one digit, so two groups
// can't both shard it.
// ILLEGAL: error: unbound-events needs a legal plan
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %0, %1 : tensor<1x1xf32>, tensor<1x1xf32>
  }
}
