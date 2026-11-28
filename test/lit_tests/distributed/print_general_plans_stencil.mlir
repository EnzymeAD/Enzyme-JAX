// RUN: enzymexlamlir-opt "--distributed-print-general-plans=derivation=tblock,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DESCRIBE
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=tblock,base,base holdings=0;-;0;0|-;-;-;-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PRICE

// A stencil of 4 steps, through tblock's first choice: two stencils of 2
// steps on the same digits, both reading the stencil's kernel.
// DESCRIBE: remark: general plan: derivation tblock(2 : i64)[base, base]
// DESCRIBE: term 0 stencil from tblock(2 : i64): inputs [tensor 0, tensor 1] outputs [tensor 2] key stencil params {radius = 1 : i64, steps = 2 : i64}
// DESCRIBE-NEXT: term 1 stencil from tblock(2 : i64): inputs [tensor 2, tensor 1] outputs [tensor 3]
// DESCRIBE: boundary input 0 = tensor 0: dim 0 [d0 d4 d6 d8 d10 d12] dim 1 [d1 d5 d7 d9 d11]
// DESCRIBE-NEXT: boundary input 1 = tensor 1: dim 0 [d2] dim 1 [d3]

// Each data tensor carries 11 plan digits, and plan 0 holds the first, d0:
// the holding is read against the tensor's own digits, whichever they are.
// The kernel is never held. The top digit of dimension 0 held throughout:
// each stencil gathers its halos over the pair. Replicated, neither
// communicates.
//
// With d0 held, each stencil's first run ends in the slab transpose that its
// halo all-gather reads, which is fused. The two transposes that put the
// gathered halos back in the blocked form read a slice of the gather and
// feed a concatenate, so they stay priced: one fused transpose per term.
// Replicated, the tile is already in blocked order and there is no
// transpose to fuse.
// PRICE: plan 0
// PRICE-NEXT: term 0 stencil cost {{[0-9.]+}} fused transposes 1{{$}}
// PRICE: part collective
// PRICE: term 1 stencil cost {{[0-9.]+}} fused transposes 1{{$}}
// PRICE: part collective
// PRICE: plan 1
// PRICE-NOT: collective
// PRICE-NOT: fused
// PRICE: total {{[0-9.]+}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 4} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}
