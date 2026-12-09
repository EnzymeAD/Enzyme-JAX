// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu1)" | FileCheck %s

// A reduction of the launch loop that is only accumulated into memory is
// split with the loop: the threads of each block combine their values with
// gpu.all_reduce, and one of them accumulates the block's reduction.

// CHECK-LABEL: func.func @reduction(
// CHECK-SAME:      %[[M:.+]]: memref<f32>)
// CHECK:         gpu.launch
// CHECK-SAME:      threads({{.*}}) in ({{.*}} = %c32{{.*}}, {{.*}} = %c1{{.*}}, {{.*}} = %c1{{.*}})
// CHECK:           %[[V:.+]] = arith.constant 1.000000e+00 : f32
// CHECK:           %[[R:.+]] = gpu.all_reduce add %[[V]] uniform
// CHECK-DAG:       %[[TX:.+]] = gpu.thread_id x
// CHECK-DAG:       %[[TY:.+]] = gpu.thread_id y
// CHECK-DAG:       %[[TZ:.+]] = gpu.thread_id z
// CHECK:           scf.if
// CHECK-NEXT:        enzyme.atomic_rmw addf %[[R]], %[[M]][] monotonic
// CHECK-NOT:       enzyme.atomic_rmw
// CHECK:           gpu.terminator
func.func @reduction(%m: memref<f32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %init = arith.constant 0.000000e+00 : f32
  %v = arith.constant 1.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
    %r = scf.parallel (%i) = (%c0) to (%c32) step (%c1) init (%init) -> f32 {
      scf.reduce(%v : f32) {
      ^bb0(%a: f32, %b: f32):
        %s = arith.addf %a, %b : f32
        scf.reduce.return %s : f32
      }
    }
    %old = enzyme.atomic_rmw addf %r, %m[] monotonic : (f32, memref<f32>) -> f32
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// Without a reduction, each thread accumulates on its own.

// CHECK-LABEL: func.func @per_thread(
// CHECK:         gpu.launch
// CHECK-NOT:       gpu.all_reduce
// CHECK:           enzyme.atomic_rmw addf
// CHECK:           gpu.terminator
func.func @per_thread(%m: memref<32xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %v = arith.constant 1.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
    scf.parallel (%i) = (%c0) to (%c32) step (%c1) {
      %old = enzyme.atomic_rmw addf %v, %m[%i] monotonic : (f32, memref<32xf32>) -> f32
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// The iterations do not fill the last block: the threads past them reduce the
// identity.

// CHECK-LABEL: func.func @bounds(
// CHECK-SAME:      %[[A:.+]]: memref<100xf32>, %[[M:.+]]: memref<f32>)
// CHECK:         gpu.launch
// CHECK:           %[[IN:.+]] = arith.cmpi ult, %{{.+}}, %c100
// CHECK:           %[[V:.+]] = scf.if %[[IN]] -> (f32) {
// CHECK:             %[[L:.+]] = memref.load %[[A]]
// CHECK:             scf.yield %[[L]] : f32
// CHECK:           } else {
// CHECK:             scf.yield %cst{{.*}} : f32
// CHECK:           }
// CHECK:           %[[R:.+]] = gpu.all_reduce add %[[V]] uniform
// CHECK:           scf.if
// CHECK-NEXT:        enzyme.atomic_rmw addf %[[R]], %[[M]][] monotonic
func.func @bounds(%a: memref<100xf32>, %m: memref<f32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %init = arith.constant 0.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    %r = scf.parallel (%i) = (%c0) to (%c100) step (%c1) init (%init) -> f32 {
      %v = memref.load %a[%i] : memref<100xf32>
      scf.reduce(%v : f32) {
      ^bb0(%x: f32, %y: f32):
        %s = arith.addf %x, %y : f32
        scf.reduce.return %s : f32
      }
    }
    %old = enzyme.atomic_rmw addf %r, %m[] monotonic : (f32, memref<f32>) -> f32
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// A reduction nothing reads is dropped with the loop's terminator.

// CHECK-LABEL: func.func @dead_reduction(
// CHECK:         gpu.launch
// CHECK-NOT:       gpu.all_reduce
// CHECK:           memref.store
// CHECK-NOT:       gpu.all_reduce
// CHECK:           gpu.terminator
func.func @dead_reduction(%a: memref<32xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %init = arith.constant 0.000000e+00 : f32
  %v = arith.constant 1.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
    %r = scf.parallel (%i) = (%c0) to (%c32) step (%c1) init (%init) -> f32 {
      memref.store %v, %a[%i] : memref<32xf32>
      scf.reduce(%v : f32) {
      ^bb0(%x: f32, %y: f32):
        %s = arith.addf %x, %y : f32
        scf.reduce.return %s : f32
      }
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}
