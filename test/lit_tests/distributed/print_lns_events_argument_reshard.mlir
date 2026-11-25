// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;2 binding=0,1 events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO-AXES
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;2 binding=0,1 events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ONE-AXIS

// The events of edges that read main's arguments (see
// search_mode_argument_reshard.mlir). Logical axis 2 is the key sequence of
// %k, which the reshard point gathers. Each RUN line is one case, named by its
// check prefix.

// events_argument_reshard: the key sequence on both mesh digits of a 2x2 mesh
// is gathered over both physical axes, which the decomposer does in two steps,
// one per axis. The first step reads main's argument, the second the first,
// and the kernel the second.
// TWO-AXES: remark: events{{$}}
// TWO-AXES-NEXT: event 0: all-gather step 1 chain 0 latency 6000 ns volume [0:128] digits [0] after input
// TWO-AXES-NEXT: event 1: all-gather step 1 chain 1 latency 6000 ns volume [1:256] digits [1] after 0
// TWO-AXES-NEXT: event 2: kernel step 2 seconds {{[0-9.e-]+}} bytes 896 inputs [1]
// TWO-AXES-NEXT: event 3: kernel step 4 seconds 0 bytes 0 inputs [2]
// TWO-AXES: remark: events match the sum of parts

// events_argument_reshard_one_axis: on a 4-way physical axis the same two
// mesh digits are one gather, whose atom covers both.
// ONE-AXIS: remark: events{{$}}
// ONE-AXIS-NEXT: event 0: all-gather step 1 chain 0 latency 7000 ns volume [0:384] digits [0 1] after input
// ONE-AXIS-NEXT: event 1: kernel step 2 seconds {{[0-9.e-]+}} bytes 896 inputs [0]
// ONE-AXIS: remark: events match the sum of parts
module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func @main(%q: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {}]>}, %k: tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"tile"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model", "tile"}, {}]>}) {
    %0 = stablehlo.custom_call @enzymexla_reshard_point(%q) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=4, j=8, k=4}, custom>} : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %1 = stablehlo.custom_call @enzymexla_reshard_point(%k) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=16, j=8, k=16}, custom>} : (tensor<16x8xf32>) -> tensor<16x8xf32>
    %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}]>]>} : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    return %2 : tensor<4x16xf32>
  }
}
