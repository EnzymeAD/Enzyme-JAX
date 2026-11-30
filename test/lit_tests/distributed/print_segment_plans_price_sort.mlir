// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b1-break,base,base,base holdings=0;0;-;-" "--distributed-print-segment-plans=mode=price plan=b1-break,base,base,base|0;-" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b1-break,base,base,base holdings=0;0;-;-" "--distributed-print-segment-plans=mode=price plan=b1-break,base,base,base|0;- atom-key=check" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=b1-break,base,base,base|0;- tile-doublings=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TILE

// The sort of 8 of print_general_plans.mlir through b1-break: its sort and
// merge hold d0 on the one mesh digit and relay to a merge that holds
// nothing. By canonical key and under atom-key=check, at the holdings the
// segment print reports:
// - the handoff relayout and the merge price as print-general-plans prices
//   them, the merge's kernel having no glue;
// - the sort costs its kernel's price: what print-general-plans prices the
//   term alone at, and two glue transposes of its 4 f32 tile (32 bytes moved
//   each, 0.011 ns), which put the flip digit d0 after the sorted ones and
//   back.
// CHECK: remark: general plan: derivation b1-break(2 : i64)[base, base, base]
// CHECK: term 0 sort cost 0.143{{$}}
// CHECK: term 1 relayout cost [[RELAYOUT:[0-9.]+]]{{$}}
// CHECK: term 2 merge_bitonic cost [[MERGE:[0-9.]+]]{{$}}
// CHECK: tensor 0 holds [d0]
// CHECK-NEXT: tensor 1 holds [d0]
// CHECK-NEXT: tensor 2 holds [-]
// CHECK-NEXT: tensor 3 holds [-]
// CHECK: segment price: total
// CHECK: term 0 sort cost 0.164{{$}}
// CHECK-NEXT: term 1 relayout cost [[RELAYOUT]]{{$}}
// CHECK-NEXT: term 2 merge_bitonic cost [[MERGE]]{{$}}
// CHECK: again: total {{[0-9.]+}} first-time atoms 0

// The unreplicated tile is the 8 f32 (32 bytes) over the one mask digit, 16
// bytes, but the contract replicates the sort, and a unit may always hold what
// it is handed: the budget is floored at the contract's 32 bytes, so the merge
// after the relayout, which holds all 32, fits.
// TILE: budget: max bytes 32
// TILE-NEXT: segment price: total

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @sort_prices_as_general_plan(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
