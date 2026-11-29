// RUN: enzymexlamlir-opt "--distributed-print-general-plans=derivation=tblock,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DESCRIBE
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=tblock,base,base holdings=0;-;0;0|1;-;1;1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PRICE

// A batched stencil of 4 steps: its key peels the batch, so tblock splits it
// as it would the unbatched stencil, and each term's tensors carry the batch
// digits.
// DESCRIBE: remark: general plan: derivation tblock(2 : i64)[base, base]
// DESCRIBE: term 0 stencil from tblock(2 : i64): {{.*}} params {radius = 1 : i64, steps = 2 : i64} roles #distributed.operator_axes<([i], [j])->([i]) {i=64, j=3}>
// DESCRIBE: term 1 stencil from tblock(2 : i64)
// DESCRIBE: tensor 0 = term 0 input 0: dim 0 [{{.*}}] batch [d1(2) d4(2)]
// DESCRIBE-NEXT: tensor 1 = term 0 input 1: dim 0 [d2(3, axis 1)] batch []

// Plan 0 holds the top data digit: the one permute on the pair carries both
// halo slabs with the 4 batch elements (2 sides x 2 halo x 4 batch x 4
// bytes), and the convolutions see the batch as their batch dimension. Plan 1
// holds the top batch digit, which needs no communication: each device
// convolves its 2 batch elements whole.
// PRICE: plan 0
// PRICE: term 0 stencil
// PRICE: part communication stablehlo.collective_permute {{.*}} bytes 64 -> 64
// PRICE-NOT: part communication
// PRICE: part stablehlo.convolution (tensor<4x36x1xf32>, tensor<3x1x1xf32>) -> (tensor<4x34x1xf32>)
// PRICE: plan 1
// PRICE-NOT: collective
// PRICE: part stablehlo.convolution (tensor<2x64x1xf32>, tensor<3x1x1xf32>) -> (tensor<2x64x1xf32>)
// PRICE-NOT: collective
// PRICE: total
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_batch(%a: tensor<64x4xf32>, %k: tensor<3xf32>) -> tensor<64x4xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k])->([i, j]) {i=64, j=4, k=3}> params {radius = 1, steps = 4} : (tensor<64x4xf32>, tensor<3xf32>) -> tensor<64x4xf32>
  return %0 : tensor<64x4xf32>
}
