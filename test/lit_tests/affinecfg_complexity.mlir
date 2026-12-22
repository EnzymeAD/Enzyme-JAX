// RUN: enzymexlamlir-opt %s --affine-cfg | FileCheck %s

// Regression test: 30-level arith.addi and arith.muli diamond DAGs must not
// cause exponential recursion in AffineCFG analyses (isValidIndex,
// isValidSymbolInt, knownTrailingZeros, addLinearTerms).

// CHECK-LABEL: func.func @addi_diamond
func.func @addi_diamond(%n: index, %arg: memref<?xf32>, %out: memref<?xf32>) {
  affine.for %i = 0 to %n {
    %a0 = arith.addi %i, %i : index
    %a1 = arith.addi %a0, %a0 : index
    %a2 = arith.addi %a1, %a1 : index
    %a3 = arith.addi %a2, %a2 : index
    %a4 = arith.addi %a3, %a3 : index
    %a5 = arith.addi %a4, %a4 : index
    %a6 = arith.addi %a5, %a5 : index
    %a7 = arith.addi %a6, %a6 : index
    %a8 = arith.addi %a7, %a7 : index
    %a9 = arith.addi %a8, %a8 : index
    %a10 = arith.addi %a9, %a9 : index
    %a11 = arith.addi %a10, %a10 : index
    %a12 = arith.addi %a11, %a11 : index
    %a13 = arith.addi %a12, %a12 : index
    %a14 = arith.addi %a13, %a13 : index
    %a15 = arith.addi %a14, %a14 : index
    %a16 = arith.addi %a15, %a15 : index
    %a17 = arith.addi %a16, %a16 : index
    %a18 = arith.addi %a17, %a17 : index
    %a19 = arith.addi %a18, %a18 : index
    %a20 = arith.addi %a19, %a19 : index
    %a21 = arith.addi %a20, %a20 : index
    %a22 = arith.addi %a21, %a21 : index
    %a23 = arith.addi %a22, %a22 : index
    %a24 = arith.addi %a23, %a23 : index
    %a25 = arith.addi %a24, %a24 : index
    %a26 = arith.addi %a25, %a25 : index
    %a27 = arith.addi %a26, %a26 : index
    %a28 = arith.addi %a27, %a27 : index
    %a29 = arith.addi %a28, %a28 : index
    %v = memref.load %arg[%a29] : memref<?xf32>
    memref.store %v, %out[%i] : memref<?xf32>
  }
  return
}

// CHECK-LABEL: func.func @muli_diamond
func.func @muli_diamond(%n: index, %arg: memref<?xi64>, %out: memref<?xi64>) {
  %c1 = arith.constant 1 : i64
  affine.for %i = 0 to %n {
    %x = arith.index_cast %i : index to i64
    %m0 = arith.muli %x, %x : i64
    %m1 = arith.muli %m0, %m0 : i64
    %m2 = arith.muli %m1, %m1 : i64
    %m3 = arith.muli %m2, %m2 : i64
    %m4 = arith.muli %m3, %m3 : i64
    %m5 = arith.muli %m4, %m4 : i64
    %m6 = arith.muli %m5, %m5 : i64
    %m7 = arith.muli %m6, %m6 : i64
    %m8 = arith.muli %m7, %m7 : i64
    %m9 = arith.muli %m8, %m8 : i64
    %m10 = arith.muli %m9, %m9 : i64
    %m11 = arith.muli %m10, %m10 : i64
    %m12 = arith.muli %m11, %m11 : i64
    %m13 = arith.muli %m12, %m12 : i64
    %m14 = arith.muli %m13, %m13 : i64
    %m15 = arith.muli %m14, %m14 : i64
    %m16 = arith.muli %m15, %m15 : i64
    %m17 = arith.muli %m16, %m16 : i64
    %m18 = arith.muli %m17, %m17 : i64
    %m19 = arith.muli %m18, %m18 : i64
    %m20 = arith.muli %m19, %m19 : i64
    %m21 = arith.muli %m20, %m20 : i64
    %m22 = arith.muli %m21, %m21 : i64
    %m23 = arith.muli %m22, %m22 : i64
    %m24 = arith.muli %m23, %m23 : i64
    %m25 = arith.muli %m24, %m24 : i64
    %m26 = arith.muli %m25, %m25 : i64
    %m27 = arith.muli %m26, %m26 : i64
    %m28 = arith.muli %m27, %m27 : i64
    %m29 = arith.muli %m28, %m28 : i64
    %or = arith.ori %m29, %c1 : i64
    %idx = arith.index_cast %or : i64 to index
    %v = memref.load %arg[%idx] : memref<?xi64>
    memref.store %v, %out[%i] : memref<?xi64>
  }
  return
}
