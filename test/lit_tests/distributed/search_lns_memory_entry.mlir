// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=40 search-moves=300 memory-capacity=1000 memory-check=true log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=40 search-moves=300 memory-capacity=1000 memory-margin=0.5 memory-check=true log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIT_MARGIN
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=40 search-moves=300 memory-capacity=1 memory-check=true log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNFIT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=40 search-moves=300 memory-check=true log-progress=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NOCAP

// Entry plans under a device memory capacity, on print_lns_memory.mlir's
// chain, whose plans hold 768 to 2048 bytes at their fullest point; nothing
// sharded holds 2048. Each check prefix is one case, and each run compares
// every evaluated plan's account with its parts. No winner is pinned.

// entry_overflowing_start: nothing sharded overflows a capacity of 1000 bytes,
// so the search starts from an entry plan of at least one draw. Whether it fits
// depends on the draws.
// FIT: lns start: entry plan, draws {{[1-9][0-9]*}}, {{fits|unfit}}, violation {{[0-9]+}}

// entry_fit_short_of_target: at memory-margin=0.5 relief aims at 500 bytes,
// under every plan's fullest point, so no draw reaches the target. An entry
// plan still takes the first draw that fits the capacity.
// FIT_MARGIN: lns memory: capacity 1000, {{.*}} entry plans {{[1-9][0-9]*}}, entry unfit 0,

// entry_unfit: no plan fits 1 byte, so every entry plan is the draw of least
// violation among its draws (4 for the start plan), and the answer's overflow
// is warned about. The least violation any plan has is 1277 bytes: on two mesh
// digits every tensor is at best a quarter, 128 bytes, held 3, 4 and 3 deep at
// the three points (383 + 511 + 383). Relief reaches it from every draw on
// this chain, so the start plan has it whichever draw it keeps.
// UNFIT: warning: distributed-search-strategies: the plan search's answer overflows the device memory capacity by {{[1-9][0-9]*}} bytes
// UNFIT: lns memory: capacity 1, {{.*}} entry plans 0, entry unfit {{[1-9][0-9]*}},
// UNFIT: lns start: entry plan, draws 4, unfit, violation 1277{{$}}

// entry_no_capacity: without a capacity the search starts from nothing
// sharded and draws no entry plan.
// NOCAP: lns memory: capacity none, {{.*}} entry plans 0, entry unfit 0, entry draws 0, entry relief steps 0, entry evictions 0
// NOCAP: lns start: nothing sharded
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %a: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %w: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
    %x = stablehlo.negate %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %x2 = stablehlo.custom_call @enzymexla_reshard_point(%x) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %y = stablehlo.exponential %x2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    %z = stablehlo.add %y, %w {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
