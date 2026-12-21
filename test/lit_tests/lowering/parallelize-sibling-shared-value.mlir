// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu1{block-size=128})" | FileCheck %s

// A pure value computed before the first of two sibling thread parallels and
// read by both stays beside them: moving it into the first parallel would
// leave the second reading an erased value.

module {
  func.func @f(%in: memref<8x128xf64, 1>, %out: memref<8x128xf64, 1>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c128 = arith.constant 128 : index
    "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c128, %c1, %c1) ({
      scf.parallel (%b) = (%c0) to (%c8) step (%c1) {
        %row = memref.subview %in[%b, 0] [1, 128] [1, 1] : memref<8x128xf64, 1> to memref<128xf64, strided<[1], offset: ?>, 1>
        scf.parallel (%t) = (%c0) to (%c128) step (%c1) {
          %v = memref.load %row[%t] : memref<128xf64, strided<[1], offset: ?>, 1>
          memref.store %v, %out[%b, %t] : memref<8x128xf64, 1>
          scf.reduce
        }
        scf.parallel (%t) = (%c0) to (%c128) step (%c1) {
          %v = memref.load %row[%t] : memref<128xf64, strided<[1], offset: ?>, 1>
          %d = arith.addf %v, %v : f64
          memref.store %d, %out[%b, %t] : memref<8x128xf64, 1>
          scf.reduce
        }
        scf.reduce
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index
    return
  }
}

// CHECK-LABEL: func.func @f(
// CHECK-SAME:    %[[IN:[a-z0-9]+]]: memref<8x128xf64, 1>
// CHECK:         scf.parallel (%[[B:.+]]) =
// CHECK-NEXT:      %[[ROW:.+]] = memref.subview %[[IN]][%[[B]], 0]
// CHECK-NEXT:      scf.parallel
// CHECK-NEXT:        memref.load %[[ROW]]
// CHECK:           scf.parallel
// CHECK-NEXT:        memref.load %[[ROW]]
