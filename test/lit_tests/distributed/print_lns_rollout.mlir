// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=1 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SERIAL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=0,1 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO-LINKS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {axis_collectives_in_flight = [0], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=0,1 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ONE-AXIS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {axis_collectives_in_flight = [1], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=0,1 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ONE-AXIS-SERIAL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<8, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2 binding=0,1,2 rollout=true" %S/print_lns_rollout_three_dots.mlir.txt -o /dev/null 2>&1 | FileCheck %s --check-prefix=THREE-DEFAULT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<8, 1>] {axis_collectives_in_flight = [2], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2 binding=0,1,2 rollout=true" %S/print_lns_rollout_three_dots.mlir.txt -o /dev/null 2>&1 | FileCheck %s --check-prefix=THREE-TWO
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<8, 1>] {axis_collectives_in_flight = [0], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2 binding=0,1,2 rollout=true" %S/print_lns_rollout_three_dots.mlir.txt -o /dev/null 2>&1 | FileCheck %s --check-prefix=THREE-UNBOUNDED

// The rollout of a bound plan of two independent matmuls on a 2x2 mesh,
// beside its sum of parts and its critical-path model. Logical axis 0 is the
// first dot_general's contracting axis, 1 the second's. Each RUN line is one
// case, named by its check prefix. Memory carries 1e9 B/ns, so a 4-byte
// all-reduce's memory traffic takes no visible time and the cases show only
// how communication overlaps the kernels and other communication. Kernels take
// about 4e-6 ns. No channel fills in any case, so the model, which times
// every event alone under the same in-flight rule, equals the rollout.

// rollout_serial_equals_sum: the second dot's axis on mesh digit 1. Its one
// all-reduce (event 2: 6000 ns of latency and 4 B over 50 B/ns) follows the
// last kernel and overlaps nothing, so `end` (event 3) waits for it and the
// time is the sum of parts: 6000.08 ns, printed as 6000. The model's critical
// path holds the second kernel (event 1), its all-reduce and `end`. The first
// kernel (event 0) ends at about 4e-6 ns, near the model's tolerance of 0, so
// whether the path also reaches it depends on kernel pricing and is left
// unchecked.
// SERIAL: remark: rollout time 6000 ns, sum of parts 6000 ns
// SERIAL-NEXT: model time 6000 ns critical [{{(0 )?}}1 2 3]
// SERIAL-NEXT: op 0: step 0 start 0 finish 0 delay 0
// SERIAL-NEXT: op 1: step 1 start 0 finish 0 delay 0
// SERIAL-NEXT: op 3: step 4 start 6000 finish 6000 delay 6000

// rollout_overlap_two_links: each dot's axis on a mesh digit of its own
// physical axis. The first all-reduce (event 2, on axis 0's link) runs during
// the second kernel and the second all-reduce (event 3, on axis 1's link), so
// the time is one all-reduce's 6000 ns against a sum of 12000 ns.
// TWO-LINKS: remark: rollout time 6000 ns, sum of parts 12000 ns
// TWO-LINKS-NEXT: model time 6000 ns
// TWO-LINKS: op 4: step 4 start 6000 finish 6000 delay 6000

// rollout_one_axis_unbounded: both dots' axes on the two mesh digits of one
// 4-way physical axis, with no limit on collectives in flight. Both
// all-reduces (events 2 and 3) are admitted at 0 and their latencies overlap,
// so the time is 6000 ns.
// ONE-AXIS: remark: rollout time 6000 ns, sum of parts 12000 ns
// ONE-AXIS-NEXT: model time 6000 ns
// ONE-AXIS: event 3: start 0 finish 6000

// rollout_one_axis_serial: as rollout_one_axis_unbounded with one collective
// in flight on the axis: event 3 is admitted when event 2 finishes, so the
// latencies add up to 12000 ns in the rollout and in the model. The
// rollout's wait on event 3 while it is queued goes to event 2, which holds
// the axis, and both paths reach event 2 through event 3.
// ONE-AXIS-SERIAL: remark: rollout time 12000 ns, sum of parts 12000 ns
// ONE-AXIS-SERIAL-NEXT: model time 12000 ns critical [0 2 3 4]
// ONE-AXIS-SERIAL: op 4: step 4 start 12000 finish 12000 delay 12000 slices [2: 6000 3: 6000]
// ONE-AXIS-SERIAL: event 3: start 6000 finish 12000
// ONE-AXIS-SERIAL: rollout critical [0 2 3 4]

// The THREE- cases roll out three independent dots
// (print_lns_rollout_three_dots.mlir.txt), each dot's axis on one of the
// three mesh digits of one 8-way physical axis, so their all-reduces (events
// 3, 4 and 5, 6000 ns each) are ready together on one link.

// rollout_default_two_in_flight: a mesh without axis_collectives_in_flight
// keeps two in flight, so event 5 is admitted when the first two finish.
// THREE-DEFAULT: remark: rollout time 12000 ns, sum of parts 18000 ns
// THREE-DEFAULT-NEXT: model time 12000 ns
// THREE-DEFAULT: event 5: start 6000 finish 12000

// rollout_two_in_flight: stating two in flight gives the default's time.
// THREE-TWO: remark: rollout time 12000 ns, sum of parts 18000 ns
// THREE-TWO-NEXT: model time 12000 ns

// rollout_unbounded_in_flight: with no limit all three latencies overlap.
// THREE-UNBOUNDED: remark: rollout time 6000 ns, sum of parts 18000 ns
// THREE-UNBOUNDED-NEXT: model time 6000 ns
// THREE-UNBOUNDED: event 5: start 0 finish 6000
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
