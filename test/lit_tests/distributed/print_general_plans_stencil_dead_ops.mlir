// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price holdings=0,-;-,-;0,-" %s 2>&1 >/dev/null | FileCheck %s

// A stencil on a two-axis mesh holding one data digit on axis 0: its
// lowering decodes both mesh digits' coordinates but reads only axis 0's, so
// pricing the communicating term erases the other's dead decode ops before
// cutting the body into runs. The term prices, with its halo shifts.
// CHECK: remark: general plan: derivation base
// CHECK-NEXT: term 0 stencil cost {{[0-9.]+}}
// CHECK: part communication stablehlo.collective_permute
// CHECK: total {{[0-9.]+}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
func.func @stencil(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 2} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}
