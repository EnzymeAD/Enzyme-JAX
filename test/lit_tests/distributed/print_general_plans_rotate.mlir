// RUN: enzymexlamlir-opt "--distributed-print-general-plans=derivation=base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DESCRIBE
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=base holdings=0;0|1;1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PRICE

// A rotate along dimension 1, between batch dimensions: its key peels both
// batch dimensions, leaving the rotated one as the key's dimension 0.
// DESCRIBE: term 0 rotate from operator: {{.*}} key rotate params {amount = 1 : i64, dimension = 0 : i64} roles #distributed.operator_axes<([i])->([i]) {i=16}>

// Plan 0 holds the top digit of the leading batch dimension, which needs no
// communication; plan 1 holds the rotated dimension's top digit, whose base
// case sends one strip of 4 x 8 batch elements to its neighbour.
// PRICE: plan 0
// PRICE-NOT: part communication
// PRICE: plan 1
// PRICE: part communication stablehlo.collective_permute {{.*}} bytes 128 -> 128
// PRICE: total
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @rotate_inner_dimension(%a: tensor<4x16x8xf32>) -> tensor<4x16x8xf32> {
  %0 = distributed.Term "rotate"(%a) roles <([i, j, k])->([i, j, k]) {i=4, j=16, k=8}> params {amount = 1, dimension = 1} : (tensor<4x16x8xf32>) -> tensor<4x16x8xf32>
  return %0 : tensor<4x16x8xf32>
}
