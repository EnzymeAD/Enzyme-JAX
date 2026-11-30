// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b2,base,b2,base,b3,base holdings=-;-;-;-" "--distributed-print-segment-plans=mode=price plan=b2,base,b2,base,b3,base|-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LOCAL
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b2,base,b2,base,b3,base holdings=-;-;-;-" "--distributed-print-segment-plans=mode=price plan=b2,base,b2,base,b3,base|- atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LOCAL
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b2,base,b2,base,b3,base holdings=0;0;0;0|1;1;1;1" "--distributed-print-segment-plans=mode=price plan=b2,base,b2,base,b3,base|0" "--distributed-print-segment-plans=mode=price plan=b2,base,b2,base,b3,base|1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=HELD
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=b2,base,b2,base,b3,base holdings=0;0;0;0|1;1;1;1" "--distributed-print-segment-plans=mode=price plan=b2,base,b2,base,b3,base|0 atom-key=check" "--distributed-print-segment-plans=mode=price plan=b2,base,b2,base,b3,base|1 atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=HELD

// A segment plan prices each term as its kernel, with the glue (reshapes and
// transposes) that converts views between the plan's terms, where
// print-general-plans prices the term alone. The unit is a bitonic merge of 8
// on a mesh of 2, through three compare-exchange swaps, over its digits d0, d1
// and d2 in turn. A swap's own view puts its digit's dimension first, so:
// - the first swap's kernel only reshapes the merge's operand;
// - the second transposes its operand, from the first swap's view;
// - the third transposes its operand and its result, back to the merge's
//   order.

// Nothing held: the three swaps are one term at one assignment, so alone they
// cost the same. Their kernels differ only in glue: no transpose, one and two
// of the 8 f32 tile, each moving 64 bytes at the default 3000 bytes/ns
// (0.021 ns). A ledger that keyed the kernels alike would give all three the
// first one's price.
// LOCAL: remark: general plan:
// LOCAL: term 0 srt_swap cost [[SWAP:[0-9.]+]]{{$}}
// LOCAL: term 1 srt_swap cost [[SWAP]]{{$}}
// LOCAL: term 2 srt_swap cost [[SWAP]]{{$}}
// LOCAL: segment price:
// LOCAL: term 0 srt_swap cost 0.509{{$}}
// LOCAL-NEXT: term 1 srt_swap cost 0.531{{$}}
// LOCAL-NEXT: term 2 srt_swap cost 0.552{{$}}

// d0 or d1 held on the mesh digit: one swap communicates over the held digit
// and the other two stay local on a 4 f32 tile, so the two plans' terms alone
// cost the same.
// HELD: remark: general plan:
// HELD: plan 0
// HELD: total [[ALONE:[0-9.]+]]{{$}}
// HELD: plan 1
// HELD: total [[ALONE]]{{$}}

// With their kernels' glue the plans differ. A local kernel pays 0.011 ns per
// transpose of its tile (32 bytes moved). Glue around a swap that communicates
// is free when it moves only the held digit's dimension, of extent 1 on the
// tile: that transpose is a reshape.
// - d0 held: the second swap pays one transpose and the third two.
// - d1 held: the first swap has none, the second communicates and its
//   transpose moves only d1, and the third pays two.
// HELD: segment plan: b2,base,b2,base,b3,base|0
// HELD: segment price: total {{[0-9.]+}} terms [[HELD0:[0-9.]+]] ends
// HELD: term 1 srt_swap cost 0.267{{$}}
// HELD-NEXT: term 2 srt_swap cost 0.277{{$}}
// HELD: segment plan: b2,base,b2,base,b3,base|1
// HELD-NOT: terms [[HELD0]] ends
// HELD: term 0 srt_swap cost 0.256{{$}}
// HELD: term 2 srt_swap cost 0.277{{$}}

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @merge_plans_differ_in_glue(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "merge_bitonic"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
