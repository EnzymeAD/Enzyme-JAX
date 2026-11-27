// RUN: enzymexlamlir-opt "--distributed-print-general-plans=derivation=b1,b1,b1,b3,base,b2,base,b3,base,b2,base,b2,base,b3,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DESCRIBE
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b1,b1,b1,b3,base,b2,base,b3,base,b2,base,b2,base,b3,base holdings=0;0;0;0;0;0;0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PRICE
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price holdings=0;0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=REFUSED
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=derivation=b1,base,b2-break,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=BREAK
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b1,base,b2-break,base,base,base holdings=0;0;0;0;0|-;-;-;-;-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PLANS
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=derivation=b1-break,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SORT-BREAK
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b1-break,base,base,base holdings=0;0;-;-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SORT-BREAK-PRICE

// distributed-print-general-plans on an 8-element sort on a mesh of 2. The
// derivation is the full bitonic network: b1 down to sorts of 2, each merge
// split by b2 down to b3, so every term is a srt_swap. In IR order the swaps
// are over d2 (flips d0, d1), d1 then d2 (flip d0), then d0, d1, d2: the
// sorting network's stages.

// DESCRIBE: remark: general plan: derivation b1(2 : i64)[b1(2 : i64)[b1(2 : i64)[b3(unit)[base]], b2(2 : i64)[base, b3(unit)[base]]], b2(2 : i64)[base, b2(2 : i64)[base, b3(unit)[base]]]]
// DESCRIBE-NEXT: mesh digits: 0 = axis 0 stride 1 extent 2; held: [0]
// DESCRIBE-NEXT: term 0 srt_swap from b3(unit): inputs [tensor 0] outputs [tensor 1] key srt_swap params {flip_dimensions = 2 : i64}
// DESCRIBE-NEXT: term 1 srt_swap from b2(2 : i64): inputs [tensor 1] outputs [tensor 2] key srt_swap params {flip_dimensions = 1 : i64}
// DESCRIBE-NEXT: term 2 srt_swap from b3(unit): inputs [tensor 2] outputs [tensor 3]
// DESCRIBE-NEXT: term 3 srt_swap from b2(2 : i64): inputs [tensor 3] outputs [tensor 4] key srt_swap roles
// DESCRIBE-NEXT: term 4 srt_swap from b2(2 : i64)
// DESCRIBE-NEXT: term 5 srt_swap from b3(unit)
// DESCRIBE-NEXT: tensor 0 = term 0 input 0: dim 0 [d2(2, axis 0)] dim 1 [d0(2, axis 1)] dim 2 [d1(2, axis 2)] batch []
// DESCRIBE: tensor 4 = term 3 output 0: dim 0 [d0(2, axis 0)] batch [d1(2) d2(2)]

// Every tensor holds d0, the top digit. Only term 3 swaps over it, so only
// its parts hold a collective, an all-gather over the pair; the other swaps
// are local.
// PRICE: remark: general plan: derivation
// PRICE-NEXT: term 0 srt_swap cost {{[0-9.]+}}
// PRICE-NOT: collective
// PRICE: term 3 srt_swap cost {{[0-9.]+}}
// PRICE-NEXT: part collective, element bytes 4
// PRICE-NEXT: mesh0.0: extent 2 stride 1 in tile(out3.0) out replicate => all-gather
// PRICE: term 4 srt_swap cost {{[0-9.]+}}
// PRICE-NOT: collective
// PRICE: total {{[0-9.]+}}

// The base derivation is the one sort, whose ordered digits must be local: a
// held one is refused, and the plan has no price.
// REFUSED: remark: general plan: derivation base
// REFUSED-NEXT: term 0 sort refused: its base case does not admit (2@0 2 2) -> (2@0 2 2)
// REFUSED-NEXT: total inf: 1 terms refused
// b1, then b2-break on the merge: a relayout moves the merge's remaining
// digits d1 d3 onto fresh ones, d2 d4, and the merge writes them back to d1
// d3. The boundary lines give the sort's input and output digits in their
// dimension, major-first.
// BREAK: tensor 4 = term 3 output 0
// BREAK-NEXT: boundary input 0 = tensor 0: dim 0 [d0 d1 d3]
// BREAK-NEXT: boundary output 0 = tensor 4: dim 0 [d0 d1 d3]
// BREAK-NEXT: relayout term 2: d1->d2 d3->d4

// Two plans of that derivation in one run, each under its header: d0 held
// throughout, then everything replicated.
// PLANS: remark: general plan: derivation b1(2 : i64)[base, b2-break(2 : i64)[base, base, base]]
// PLANS-NEXT: plan 0
// PLANS-NEXT: term 0 sort cost
// PLANS: term 1 srt_swap cost
// PLANS-NEXT: part collective
// PLANS: total {{[0-9.]+}}
// PLANS-NEXT: plan 1
// PLANS-NEXT: term 0 sort cost
// PLANS-NOT: collective
// PLANS: total {{[0-9.]+}}

// b1-break: the sort of the low digits with d0 as its flip dimension, then a
// relayout moving every digit onto fresh ones for the merge, which writes the
// sort's output digits back.
// SORT-BREAK: remark: general plan: derivation b1-break(2 : i64)[base, base, base]
// SORT-BREAK: term 0 sort from b1-break(2 : i64): inputs [tensor 0] outputs [tensor 1] key sort params {flip_dimensions = 1 : i64}
// SORT-BREAK-NEXT: term 1 relayout from b1-break(2 : i64): inputs [tensor 1] outputs [tensor 2]
// SORT-BREAK-NEXT: term 2 merge_bitonic from b1-break(2 : i64): inputs [tensor 2] outputs [tensor 3]
// SORT-BREAK: relayout term 1: d0->d2 d1->d4 d3->d5

// With the flip digit d0 held through the sort, the relayout gathers it so
// the merge is a local sort; neither sort term communicates.
// SORT-BREAK-PRICE: remark: general plan: derivation b1-break(2 : i64)[base, base, base]
// SORT-BREAK-PRICE-NEXT: term 0 sort cost {{[0-9.]+}}
// SORT-BREAK-PRICE-NOT: collective
// SORT-BREAK-PRICE: term 1 relayout cost {{[0-9.]+}}
// SORT-BREAK-PRICE-NEXT: part collective
// SORT-BREAK-PRICE: term 2 merge_bitonic cost {{[0-9.]+}}
// SORT-BREAK-PRICE-NOT: collective
// SORT-BREAK-PRICE: total {{[0-9.]+}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @sort(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
