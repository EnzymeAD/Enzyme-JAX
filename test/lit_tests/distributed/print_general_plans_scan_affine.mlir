// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=0;0;0;-;-;4;0" %s 2>&1 >/dev/null | FileCheck %s

// An affine scan of 16 through the block rule's first choice, priced with the
// blocks' top digit held, as print_general_plans_scan.mlir prices the add
// scan. Every scan kind of the derivation carries the affine monoid: the
// scans reduce the a and b halves of the pair together, the exclusive scan
// pads each half with its own identity, and the combine composes the totals
// with the blocks on the pair's halves.
// CHECK: remark: general plan: derivation block(4 : i64)[base, base, base, base, base, base]
// CHECK-NEXT: term 0 scan cost {{[0-9.]+}}
// CHECK: part stablehlo.reduce_window (tensor<1x2x4xf32>, tensor<1x2x4xf32>, tensor<f32>, tensor<f32>) -> (tensor<1x2x4xf32>, tensor<1x2x4xf32>)
// CHECK: term 1 scan_total cost {{[0-9.]+}}
// CHECK: term 3 scan cost {{[0-9.]+}}
// CHECK: part stablehlo.reduce_window (tensor<1x4xf32>, tensor<1x4xf32>, tensor<f32>, tensor<f32>)
// CHECK-NEXT: part stablehlo.constant () -> (tensor<f32>) {value = dense<1.000000e+00> : tensor<f32>}
// CHECK-NEXT: part stablehlo.pad
// CHECK-NEXT: part stablehlo.constant () -> (tensor<f32>) {value = dense<0.000000e+00> : tensor<f32>}
// CHECK-NEXT: part stablehlo.pad
// CHECK: term 5 scan_combine cost {{[0-9.]+}}
// CHECK-NEXT: part stablehlo.broadcast_in_dim
// CHECK-COUNT-4: part stablehlo.slice
// CHECK-NEXT: part stablehlo.multiply
// CHECK-NEXT: part stablehlo.multiply
// CHECK-NEXT: part stablehlo.add
// CHECK-NEXT: part stablehlo.concatenate
// CHECK-NEXT: total {{[0-9.]+}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_affine(%a: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}
