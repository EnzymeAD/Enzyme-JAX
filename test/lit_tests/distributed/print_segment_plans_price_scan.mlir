// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=-;-;-;-;-;-;-" "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|-;-" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=-;-;-;-;-;-;-" "--distributed-print-segment-plans=mode=price plan=block,base,base,base,base,base,base|-;- atom-key=check" %s 2>&1 >/dev/null | FileCheck %s

// The affine scan of print_general_plans_scan_affine.mlir through block, with
// nothing held: two segments joined by two handoffs, one each way, and a
// two-input combine. Its derivation terms price as print-general-plans prices
// them, and the min-sum tables read at the plan agree with its estimate
// (the print fails otherwise), by canonical key and under atom-key=check.
// CHECK: remark: general plan: derivation block(4 : i64)[base, base, base, base, base, base]
// CHECK: total [[TERMS:[0-9.]+]]
// CHECK: segment price: total {{[0-9.]+}} terms [[TERMS]] ends
// CHECK: tables at the plan
// CHECK: again: total {{[0-9.]+}} first-time atoms 0

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_prices_as_general_plan(%a: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}
