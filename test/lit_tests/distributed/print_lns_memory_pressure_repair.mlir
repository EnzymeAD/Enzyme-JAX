// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0,2;3 binding=0,1 remove=0@0,2@0 memory-capacity=530000 repair=pressure" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFILL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=2;3 binding=0,1 remove=2@0 memory-capacity=530000 repair=pressure" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OVER

// The plan search's pressure repair (distributed-print-plan-digits
// repair=pressure) of a given plan less `remove`, on 2x2 devices at a capacity
// of 530000 bytes. One program: a (256x256, axes 0 and 1) is moved across an
// edge (axis 0 becomes axis 2) and squared by a dot into d (axes 2 and 3).
// Each check prefix is one case.

// pressure_repair_refill: the given [2:{0,2} 2:{3}] fits (327680 bytes at
// its fullest), so the repair aims at the capacity. Taking out axes 0 and 2
// leaves [2:{3}], 524288 bytes, which meets the aim: relief places nothing.
// The greedy fill then adds axis 2 in a new group, the add of most gain, but
// alone on the edge's output it holds a copy of a: 589824 bytes. The second
// relief seats axis 0 beside it, so the edge moves nothing, and the plan fits.
// REFILL: remark: repair pressure draft [2:{3}] aim 530000
// REFILL-NEXT: add 2:2 into new: gain {{.*}}
// REFILL-NEXT: place 0:2 in 1 relief 59824
// REFILL-NEXT: fits [2:{3} 2:{0,2}]

// pressure_repair_over: the given [2:{2} 2:{3}] holds 589824 bytes, over the
// capacity, so the repair aims at the target, (1 - 0.02) * 530000 = 519400.
// The draft [2:{3}] holds 524288, above it, and relief places a second digit
// of axis 3. The fill adds nothing.
// OVER: remark: repair pressure draft [2:{3}] aim 519400
// OVER-NEXT: place 3:2 in new relief 4888
// OVER-NEXT: fits [2:{3} 2:{3}]
module {
  sdy.mesh @mesh = <["x"=2]>
  func.func @main(%a: tensor<256x256xf32>) -> (tensor<256x256xf32>) {
    %a2 = stablehlo.custom_call @enzymexla_reshard_point(%a) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, j]) {i=256, j=256, k=256}, custom>} : (tensor<256x256xf32>) -> tensor<256x256xf32>
    %d = stablehlo.dot_general %a2, %a2, contracting_dims = [1] x [0] : (tensor<256x256xf32>, tensor<256x256xf32>) -> tensor<256x256xf32>
    return %d : tensor<256x256xf32>
  }
}
