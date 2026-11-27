// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=0,4;0,4;0,4;-,-;-,-;0,4;0,4" "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|0,4;-,-" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=0,4;0,4;0,4;-,-;-,-;0,4;0,4" "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|0,4;-,- atom-key=check" %s 2>&1 >/dev/null | FileCheck %s

// The add scan of print_general_plans_scan.mlir on a 2x2 mesh, through block,
// with h's two digits (d0 and d4) held, one per mesh digit, across segment 0,
// the relayed exclusive totals included. It has its own file because its mesh
// has two mask digits, so its holdings differ from those of
// print_segment_plans_price_scan.mlir.
// Its terms price as print-general-plans prices them at the same holdings, by
// canonical key and under atom-key=check.
// CHECK: remark: general plan: derivation block(4 : i64)[base, base, base, base, base, base]
// CHECK: total [[TERMS:[0-9.]+]]
// CHECK: segment price: total {{[0-9.]+}} terms [[TERMS]] ends
// CHECK: tables at the plan
// CHECK: again: total {{[0-9.]+}} first-time atoms 0

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @scan_both_block_digits_held(%a: tensor<16x4xf32>) -> tensor<16x4xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=4}> params {monoid = "add"} : (tensor<16x4xf32>) -> tensor<16x4xf32>
  return %0 : tensor<16x4xf32>
}
