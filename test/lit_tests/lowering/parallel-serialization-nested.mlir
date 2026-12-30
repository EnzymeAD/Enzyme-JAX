// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(parallel-serialization{nested-only=true})" | FileCheck %s
// RUN: enzymexlamlir-opt %s --parallel-serialization | FileCheck %s --check-prefix=ALL

// CHECK-LABEL: func.func @nested(
// CHECK:         scf.parallel (%[[I:.+]]) =
// CHECK:           %[[R:.+]] = scf.for %[[J:.+]] = %{{.+}} iter_args(%[[ACC:.+]] = %{{.+}}) -> (f32) {
// CHECK:             %[[V:.+]] = memref.load %{{.+}}[%[[I]], %[[J]]]
// CHECK:             %[[S:.+]] = arith.addf %[[ACC]], %[[V]]
// CHECK:             scf.yield %[[S]]
// CHECK:           memref.store %[[R]], %{{.+}}[%[[I]]]

// ALL-LABEL: func.func @nested(
// ALL-NOT:     scf.parallel
func.func @nested(%a: memref<32x64xf32>, %out: memref<32xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %init = arith.constant 0.000000e+00 : f32
  scf.parallel (%i) = (%c0) to (%c32) step (%c1) {
    %r = scf.parallel (%j) = (%c0) to (%c64) step (%c1) init (%init) -> f32 {
      %v = memref.load %a[%i, %j] : memref<32x64xf32>
      scf.reduce(%v : f32) {
      ^bb0(%x: f32, %y: f32):
        %s = arith.addf %x, %y : f32
        scf.reduce.return %s : f32
      }
    }
    memref.store %r, %out[%i] : memref<32xf32>
    scf.reduce
  }
  return
}
