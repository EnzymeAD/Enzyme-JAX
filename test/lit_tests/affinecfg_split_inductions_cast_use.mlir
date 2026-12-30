// RUN: enzymexlamlir-opt %s --affine-cfg | FileCheck %s

// A parallel loop variable used as its quotient and remainder by 2 is split
// into the two even though a cast of it also feeds other arithmetic: here the
// remainder written out as i - (i / 2) * 2 in i64, mixed with a signed cast,
// as GPU kernels compute a global index from a linearized block index. That
// cast reads the variable recombined from the two.
module {
  func.func @cast_use(%x: memref<?xf64>, %y: memref<?xf64>, %f: memref<?xi1>) {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c5_i64 = arith.constant 5 : i64
    %c16_i64 = arith.constant 16 : i64
    affine.parallel (%i, %j) = (0, 0) to (8, 16) {
      %v = affine.load %x[(%i floordiv 2) * 32 + (%i mod 2) * 16 + %j] : memref<?xf64>
      affine.store %v, %y[(%i floordiv 2) * 32 + (%i mod 2) * 16 + %j] : memref<?xf64>
      %a = arith.index_castui %i : index to i64
      %d = arith.divui %i, %c2 : index
      %m = arith.muli %d, %c2 : index
      %mc = arith.index_castui %m : index to i64
      %r = arith.subi %a, %mc overflow<nsw> : i64
      %n = arith.subi %c0, %j : index
      %nc = arith.index_cast %n : index to i64
      %s = arith.addi %r, %nc overflow<nsw> : i64
      %t = arith.muli %s, %c16_i64 overflow<nsw> : i64
      %b = arith.cmpi sge, %t, %c5_i64 : i64
      affine.store %b, %f[%i * 16 + %j] : memref<?xi1>
    }
    return
  }
}

// CHECK-LABEL: func.func @cast_use(
// CHECK-SAME:    %[[X:.+]]: memref<?xf64>, %[[Y:.+]]: memref<?xf64>, %[[F:.+]]: memref<?xi1>) {
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : index
// CHECK:         affine.parallel (%[[Q:.+]], %[[J:.+]], %[[R:.+]]) = (0, 0, 0) to (4, 16, 2) {
// CHECK-NEXT:      %[[V:.+]] = affine.load %[[X]][%[[J]] + %[[Q]] * 32 + %[[R]] * 16] : memref<?xf64>
// CHECK-NEXT:      affine.store %[[V]], %[[Y]][%[[J]] + %[[Q]] * 32 + %[[R]] * 16] : memref<?xf64>
// CHECK-NEXT:      %[[MAJ:.+]] = arith.muli %[[Q]], %[[C2]] overflow<nuw> : index
// CHECK-NEXT:      %[[I:.+]] = arith.addi %[[MAJ]], %[[R]] overflow<nuw> : index
// CHECK-NEXT:      %[[A:.+]] = arith.index_castui %[[I]] : index to i64
// CHECK-NEXT:      %[[M:.+]] = arith.muli %[[Q]], %[[C2]] : index
// CHECK-NEXT:      %[[MC:.+]] = arith.index_castui %[[M]] : index to i64
// CHECK-NEXT:      %{{.+}} = arith.subi %[[A]], %[[MC]] overflow<nsw> : i64
// CHECK:           affine.store %{{.+}}, %[[F]][%[[J]] + %[[Q]] * 32 + %[[R]] * 16] : memref<?xi1>
// CHECK-NEXT:    }
// CHECK-NEXT:    return
