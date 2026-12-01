// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=-;-;-;-;-;-;-" "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|-;-" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=-;-;-;-;-;-;-" "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|-;- atom-key=check" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=0;0;0;-;-;0;0" "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|0;-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=HELD
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=0;0;0;-;-;0;0" "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|0;- atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=HELD
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|1;-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=IN-BLOCK
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|2;-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PAIR
// RUN: enzymexlamlir-opt "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|0;3" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=EXCLUSIVE

// The affine scan of print_general_plans_scan_affine.mlir through block, with
// nothing held: two segments joined by two handoffs, one each way, and a
// two-input combine. The min-sum tables read at the plan agree with its
// estimate (the print fails otherwise), by canonical key and under
// atom-key=check. Its terms that convert no view (the relayouts and the
// totals' exclusive scan) price as print-general-plans prices them alone; the
// others carry their kernels' glue.
// CHECK: remark: general plan:
// CHECK: term 2 relayout cost [[GATHER:[0-9.]+]]{{$}}
// CHECK: term 3 scan cost [[TOTALS_SCAN:[0-9.]+]]{{$}}
// CHECK: term 4 relayout cost [[SLICE:[0-9.]+]]{{$}}
// CHECK: segment price: total {{[0-9.]+}} terms {{[0-9.]+}} ends
// CHECK: term 2 relayout cost [[GATHER]]{{$}}
// CHECK: term 3 scan cost [[TOTALS_SCAN]]{{$}}
// CHECK: term 4 relayout cost [[SLICE]]{{$}}
// CHECK: tables at the plan
// CHECK: again: total {{[0-9.]+}} first-time atoms 0

// The same scan with the blocks' top digit (d0) held across segment 0, as
// print_general_plans_scan_affine.mlir holds it: the combine's relayed totals
// carry d0 with the blocks, so the segment plan holds them alike. The same
// terms as above price alone.
// HELD: remark: general plan:
// HELD: term 2 relayout cost [[GATHER:[0-9.]+]]{{$}}
// HELD: term 3 scan cost [[TOTALS_SCAN:[0-9.]+]]{{$}}
// HELD: term 4 relayout cost [[SLICE:[0-9.]+]]{{$}}
// HELD: segment price: total {{[0-9.]+}} terms {{[0-9.]+}} ends
// HELD: term 2 relayout cost [[GATHER]]{{$}}
// HELD: term 3 scan cost [[TOTALS_SCAN]]{{$}}
// HELD: term 4 relayout cost [[SLICE]]{{$}}
// HELD: tables at the plan
// HELD: again: total {{[0-9.]+}} first-time atoms 0

// The blocks' in-block digit (d1, of l) is scanned by term 0, which reads it
// locally.
// IN-BLOCK: segment price: refused: segment 0: term 0 (scan) doesn't admit

// The affine pair digit (d2) is read whole by every scan kind.
// PAIR: segment price: refused: segment 0: term 0 (scan) doesn't admit

// The relayed totals' digit (d3, of h1) in segment 1 is the exclusive scan's
// scanned digit, which it reads locally.
// EXCLUSIVE: segment price: refused: segment 1: term 3 (scan) doesn't admit

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_prices_as_general_plan(%a: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}
