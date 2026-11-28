// RUN: enzymexlamlir-opt "--distributed-print-general-plans=derivation=block,base,base,base,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DESCRIBE
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price derivation=block,base,base,base,base,base,base holdings=0;0;0;-;-;0;0|0;0;0;-;-;-;0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PRICE
// RUN: enzymexlamlir-opt --distributed-print-derivations %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DERIVE

// An add scan of 16, batched over 4, through the block rule's first choice
// (blocks of 4): scan each block, take its total, relayout the totals, scan
// them exclusively, relayout the result back onto the blocks' digits and
// combine it with the blocks. The combine reads two tensors.
// DESCRIBE: remark: general plan: derivation block(4 : i64)[base, base, base, base, base, base]
// DESCRIBE: term 0 scan from block(4 : i64): inputs [tensor 0] outputs [tensor 1]
// DESCRIBE-NEXT: term 1 scan_total from block(4 : i64): inputs [tensor 1] outputs [tensor 2]
// DESCRIBE-NEXT: term 2 relayout from block(4 : i64): inputs [tensor 2] outputs [tensor 3]
// DESCRIBE-NEXT: term 3 scan from block(4 : i64): inputs [tensor 3] outputs [tensor 4] key scan params {exclusive = true, monoid = "add"}
// DESCRIBE-NEXT: term 4 relayout from block(4 : i64): inputs [tensor 4] outputs [tensor 5]
// DESCRIBE-NEXT: term 5 scan_combine from block(4 : i64): inputs [tensor 5, tensor 1] outputs [tensor 6]
// DESCRIBE: boundary input 0 = tensor 0: dim 0 [[[H0:d[0-9]+]] [[H1:d[0-9]+]] {{d[0-9]+ d[0-9]+}}]
// DESCRIBE: relayout term 2: [[H0]]->[[E0:d[0-9]+]] [[H1]]->[[E1:d[0-9]+]]
// DESCRIBE-NEXT: relayout term 4: [[E0]]->[[H0]] [[E1]]->[[H1]]

// The top digit d0 of the blocks held by the mesh digit. Plan 0: the totals
// are gathered for the local scan over the blocks, then the exclusive totals
// are placed back on the holder of d0, which they carry as the blocks do.
// Plan 1 leaves them local, which the combine refuses: its two inputs must
// hold the blocks' digits alike.
//
// Each scan transposes its tile so that the scanned digits are last, and back.
// The transpose back goes to the term's output and is fused; the first feeds
// the reduce_window and stays priced. scan_total and scan_combine have no
// transpose.
// PRICE: plan 0
// PRICE-NEXT: term 0 scan cost {{[0-9.]+}} fused transposes 1{{$}}
// PRICE-NOT: fused
// PRICE: term 2 relayout cost {{[0-9.]+}}
// PRICE-NEXT: part collective
// PRICE: term 3 scan cost {{[0-9.]+}} fused transposes 1{{$}}
// PRICE-NOT: fused
// PRICE: term 5 scan_combine cost {{[0-9.]+}}{{$}}
// PRICE: total {{[0-9.]+}}
// PRICE-NEXT: plan 1
// PRICE: term 5 scan_combine refused
// PRICE-NEXT: total inf: 1 terms refused

// The derivation engine shards a block digit through the rule.
// DERIVE: remark: derivations of scan params {monoid = "add"} roles #distributed.operator_axes<([i])->([i]) {i=16}>
// DERIVE-NEXT: 0: 0:[c0=8 L=2] by block(8 : i64)
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan(%a: tensor<16x4xf32>) -> tensor<16x4xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=4}> params {monoid = "add"} : (tensor<16x4xf32>) -> tensor<16x4xf32>
  return %0 : tensor<16x4xf32>
}
