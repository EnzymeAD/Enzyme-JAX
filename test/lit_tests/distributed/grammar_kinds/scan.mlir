// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-grammar-operators=sharding-types %s 2>&1 >/dev/null | FileCheck %s

// The scan family. A scan's scanned axes and an affine pair are local, and
// so are a scan_total's summed axes; a scan_combine's axes are all parallel.

// An add scan along dimension 0, batched over dimension 1.
// CHECK: remark: grammar scan axes {{.*}} signature [local, parallel] params {monoid = "add"}
// CHECK-NEXT: sharding types: [localize, free]
func.func @scan_add(%a: tensor<16x4xf32>) -> tensor<16x4xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=4}> params {monoid = "add"} : (tensor<16x4xf32>) -> tensor<16x4xf32>
  return %0 : tensor<16x4xf32>
}

// -----

// An affine scan: dimension 1 is the (a, b) pair, local too.
// CHECK: remark: grammar scan axes {{.*}} signature [local, local, parallel] params {monoid = "affine"}
func.func @scan_affine(%a: tensor<16x2x4xf32>) -> tensor<16x2x4xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j, k])->([i, j, k]) {i=16, j=2, k=4}> params {monoid = "affine"} : (tensor<16x2x4xf32>) -> tensor<16x2x4xf32>
  return %0 : tensor<16x2x4xf32>
}

// -----

// The totals of a scan over dimension 0: the output drops it.
// CHECK: remark: grammar scan_total axes {{.*}} signature [local, parallel] params {monoid = "add"}
func.func @scan_total(%a: tensor<16x4xf32>) -> tensor<4xf32> {
  %0 = distributed.Term "scan_total"(%a) roles <([i, j])->([j]) {i=16, j=4}> params {monoid = "add"} : (tensor<16x4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// A combine of 4 blocks' totals with the blocks' scans of 8.
// CHECK: remark: grammar scan_combine axes {{.*}} signature [parallel, parallel, parallel] params {monoid = "add"}
// CHECK-NEXT: sharding types: [free, free, free]
func.func @scan_combine(%e: tensor<4xf32>, %y: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = distributed.Term "scan_combine"(%e, %y) roles <([i], [j, k])->([j, k]) {i=4, j=4, k=8}> params {monoid = "add"} : (tensor<4xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
