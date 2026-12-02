// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=b1,base,b2-break,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SORT
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=block,base,base,base,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SCAN
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=derivation=tblock,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=STENCIL
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-segment-plans=plan=block,base,base,base,base,base,base|0;-" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SCAN-HELD

// Segments of the grammar kinds beside the dft, each at a contract that holds
// nothing. The operators are the sort, affine scan and stencil of
// print_general_plans.mlir, print_general_plans_scan_affine.mlir and
// print_general_plans_stencil.mlir, one per split. Each run's derivation is
// for one split and refused on the others, hence `not`.

// The sort of 8 through b1 and b2-break: its one relayout (term 2) is the one
// handoff, between the segment of the sort and merge before it and the
// segment of the merge after it.
// SORT: remark: segment graph: derivation b1(2 : i64)[base, b2-break(2 : i64)[base, base, base]]
// SORT: segment 0: terms [0 1] tensors [0 1 2]
// SORT-NEXT: segment 1: terms [3] tensors [3 4]
// SORT-NEXT: handoff term 2: segment 0 -> segment 1
// SORT-NEXT: end input 0 = tensor 0: segment 0
// SORT-NEXT: end output 0 = tensor 4: segment 1
// Each tensor has one reader, so there is no fan-out.
// SORT-NOT: fan-out

// The affine scan of 16 through block: the blocks' totals relay out to the
// exclusive scan's segment and its result relays back, so two segments are
// joined by two handoffs. The combine (term 5) reads the relayed result and
// the block scan's output, so this two-input term joins the block scan's
// segment, which holds both ends.
// SCAN: remark: segment graph: derivation block(4 : i64)[base, base, base, base, base, base]
// SCAN: segment 0: terms [0 1 5] tensors [0 1 2 5 6]
// SCAN-NEXT: segment 1: terms [3] tensors [3 4]
// SCAN-NEXT: handoff term 2: segment 0 -> segment 1
// SCAN-NEXT: handoff term 4: segment 1 -> segment 0
// SCAN-NEXT: end input 0 = tensor 0: segment 0
// SCAN-NEXT: end output 0 = tensor 6: segment 0
// The blocks (tensor 1) are read by the totals' scan (term 1), which reads
// the digits within a block whole, and by the combine (term 5), which can
// hold them, with no relayout on either read: the fan-out lint names them.
// SCAN: fan-out tensor 1: terms [1 5] disagree on [d{{[0-9]+.*}}]
// SCAN-NOT: fan-out
// The combine's two inputs, the blocks (tensor 1) and the relayed exclusive
// totals (tensor 5), carry the blocks' top digit as one star, so a layout
// holding it holds both alike.
// SCAN-HELD: segment plan: block,base,base,base,base,base,base|0;-
// SCAN-HELD: tensor 1 holds [[[H:d[0-9]+]]]
// SCAN-HELD: tensor 5 holds [[[H]]]

// The stencil of 4 steps through tblock: its data and its replicated kernel
// (input 1, read by both blocks) are ends of one segment with no handoff.
// STENCIL: remark: segment graph: derivation tblock(2 : i64)[base, base]
// STENCIL: segment 0: terms [0 1] tensors [0 1 2 3]
// STENCIL-NOT: segment 1
// STENCIL-NOT: handoff
// STENCIL: end input 0 = tensor 0: segment 0
// STENCIL-NEXT: end input 1 = tensor 1: segment 0
// STENCIL-NEXT: end output 0 = tensor 3: segment 0
// Both blocks read the data and the kernel alike, so no fan-out disagrees.
// STENCIL-NOT: fan-out

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @sort_relayout_is_the_handoff(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_two_handoffs_and_two_input_term(%a: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// -----

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @stencil_kernel_ends_in_one_segment(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 4} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}
