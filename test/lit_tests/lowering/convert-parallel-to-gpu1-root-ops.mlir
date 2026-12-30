// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu1)" | FileCheck %s

// A pure root op whose operand is read at the root of the wrapper cannot be
// hoisted above the wrapper. As the grid may overwrite what is read, the
// negation is computed before the grid and passed to it through device memory.

module {
  func.func @root_load(%buf: memref<f64, 1>, %out: memref<64xf64, 1>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c64, %c1, %c1) ({
      %v = memref.load %buf[] : memref<f64, 1>
      %n = arith.negf %v : f64
      scf.parallel (%i) = (%c0) to (%c64) step (%c1) {
        memref.store %n, %out[%i] : memref<64xf64, 1>
        scf.reduce
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index
    return
  }
}

// CHECK-LABEL: func.func @root_load
// CHECK-SAME:    (%[[BUF:.+]]: memref<f64, 1>, %[[OUT:.+]]: memref<64xf64, 1>)
// CHECK:         %[[CACHE:.+]] = gpu.alloc () : memref<f64>
// CHECK:         gpu.launch
// CHECK:           %[[V:.+]] = memref.load %[[BUF]][] : memref<f64, 1>
// CHECK:           %[[N:.+]] = arith.negf %[[V]] : f64
// CHECK:           memref.store %[[N]], %[[CACHE]][] : memref<f64>
// CHECK:         gpu.launch
// CHECK:           %[[TID:.+]] = gpu.thread_id x
// CHECK:           %[[C:.+]] = memref.load %[[CACHE]][] : memref<f64>
// CHECK:           memref.store %[[C]], %[[OUT]][%[[TID]]] : memref<64xf64, 1>
