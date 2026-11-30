// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1,3" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 leaf=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF-UNIT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1,3 binding=0 leaf=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEAF-SHARED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 moves=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES-SHARED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1,3;2 moves=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MOVES-DROP

// digits_unit_slot_conflicts: a derivation unit's logical axes conflict only
// as its recorded slot conflicts say (see unit_slot_conflicts.mlir), which need
// not relate every pair of its slots. The 64-point fft's input reads as axes 0,
// 1 and 2, which conflict among themselves; the output's sharded axis 3
// conflicts with none of them, so it may share a group with axis 1.
// CHECK: logical axis 0: primes [2] conflicts [0 1 2]
// CHECK: logical axis 1: primes [2 2 2 2] conflicts [0 1 2]
// CHECK: logical axis 2: primes [2] conflicts [0 1 2]
// CHECK: logical axis 3: primes [2 2 2 2 2] conflicts [3]
// CHECK: plan [2:{1,3}]: legal

// leaf_unit: sharding a digit of the fft's input gives a contract the fixed
// plan accepts, and the leaf's parts match the applied IR with the unit
// manifested.
// LEAF-UNIT: remark: leaf{{$}}
// LEAF-UNIT-NEXT: logical axis 0: [2 local]
// LEAF-UNIT-NEXT: logical axis 1: [2@0, 8 local]
// LEAF-UNIT-NEXT: logical axis 2: [2 local]
// LEAF-UNIT-NEXT: logical axis 3: [32 local]
// LEAF-UNIT-NEXT: cost: kernels {{.*}} collectives
// LEAF-UNIT: remark: leaf parts match the applied IR

// leaf_shared_group: the non-conflicting axes 1 and 3 share a group, so both
// read the same mesh digit.
// LEAF-SHARED: remark: leaf{{$}}
// LEAF-SHARED: logical axis 1: [2@0, 8 local]
// LEAF-SHARED: logical axis 3: [2@0, 16 local]
// LEAF-SHARED-NEXT: cost: kernels {{.*}} collectives
// LEAF-SHARED: remark: leaf parts match the applied IR

// moves_shared: axis 3 conflicts with nothing else, so it may join axis 1's
// group as well as start a new one; the other axes may only start one.
// MOVES-SHARED: remark: moves{{$}}
// MOVES-SHARED: addable axis 2 prime 2: groups [new]
// MOVES-SHARED-NEXT: addable axis 3 prime 2: groups [0 new]
// MOVES-SHARED: add axis 3 prime 2 at 0: [2:{1,3}]
// MOVES-SHARED-NEXT: add axis 3 prime 2 at new: [2:{1} 2:{3}]

// moves_drop: dropping one axis of a shared group keeps the group with the
// other; dropping the only axis of a group deletes it.
// MOVES-DROP: remark: moves{{$}}
// MOVES-DROP-NEXT: sharded [1@0 3@0 2@1]
// MOVES-DROP: drop 1@0: [2:{2} 2:{3}]
// MOVES-DROP-NEXT: drop 3@0: [2:{1} 2:{2}]
// MOVES-DROP-NEXT: drop 2@1: [2:{1,3}]
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
