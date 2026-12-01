// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=tblock,base,base holdings=0;-;0;0" "--distributed-print-segment-plans=mode=price plan=tblock,base,base|0" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=tblock,base,base holdings=0;-;0;0" "--distributed-print-segment-plans=mode=price plan=tblock,base,base|0 atom-key=check" %s 2>&1 >/dev/null | FileCheck %s

// The stencil of print_general_plans_stencil.mlir through tblock, its data
// held on the one mesh digit and its 3x3 kernel (input 1) replicated: two
// two-input terms that exchange halos, in one segment, at the holdings the
// segment print reports. It prices, by canonical key and under
// atom-key=check, and its terms, which convert no view, price as
// print-general-plans prices them alone.
// CHECK: remark: general plan:
// CHECK: term 0 stencil cost [[FIRST:[0-9.]+]]{{$}}
// CHECK: term 1 stencil cost [[SECOND:[0-9.]+]]{{$}}
// CHECK: tensor 0 holds [d0]
// CHECK-NEXT: tensor 1 holds [-]
// CHECK-NEXT: tensor 2 holds [d0]
// CHECK-NEXT: tensor 3 holds [d0]
// CHECK: segment price: total {{[0-9.]+}} terms {{[0-9.]+}} ends
// CHECK: term 0 stencil cost [[FIRST]]{{$}}
// CHECK: term 1 stencil cost [[SECOND]]{{$}}
// CHECK: again: total {{[0-9.]+}} first-time atoms 0

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_prices_as_general_plan(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 4} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}
