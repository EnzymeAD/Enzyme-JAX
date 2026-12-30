// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu1)" | FileCheck %s
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu1{block-size=256})" | FileCheck %s --check-prefix=BLOCK256
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu1{emit-alternatives=true})" | FileCheck %s --check-prefix=ALT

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

// The threads of a block run the inner loop, which is large enough to fill a
// warp, and one of them accumulates into the row.

// BLOCK256-LABEL: func.func @nested_reduction(
// BLOCK256-SAME:      %[[A:.+]]: memref<4x128x128xf32>, %[[ROWS:.+]]: memref<138xf32>)
// BLOCK256:         gpu.launch
// BLOCK256-SAME:      threads({{.*}}) in ({{.*}} = %c128{{.*}}, {{.*}} = %c1{{.*}}, {{.*}} = %c1{{.*}})
// BLOCK256:           %[[J:.+]] = gpu.block_id y
// BLOCK256:           %[[V:.+]] = memref.load %[[A]]
// BLOCK256:           %[[R:.+]] = gpu.all_reduce add %[[V]] uniform
// BLOCK256:           scf.if
// BLOCK256-NEXT:        %[[ROW:.+]] = arith.addi %[[J]], %c5
// BLOCK256-NEXT:        enzyme.atomic_rmw addf %[[R]], %[[ROWS]][%[[ROW]]] monotonic
// BLOCK256:           gpu.terminator
func.func @nested_reduction(%a: memref<4x128x128xf32>, %rows: memref<138xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %c128 = arith.constant 128 : index
  %n = arith.constant 128 : index
  %init = arith.constant 0.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    scf.parallel (%i, %j) = (%c0, %c0) to (%c4, %c128) step (%c1, %c1) {
      %r = scf.parallel (%k) = (%c0) to (%n) step (%c1) init (%init) -> f32 {
        %v = memref.load %a[%i, %j, %k] : memref<4x128x128xf32>
        scf.reduce(%v : f32) {
        ^bb0(%x: f32, %y: f32):
          %s = arith.addf %x, %y : f32
          scf.reduce.return %s : f32
        }
      }
      %row = arith.addi %j, %c5 : index
      %old = enzyme.atomic_rmw addf %r, %rows[%row] monotonic : (f32, memref<138xf32>) -> f32
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// The inner loop does not fill a warp: each thread runs all of it.

// BLOCK256-LABEL: func.func @nested_reduction_small(
// BLOCK256:         gpu.launch
// BLOCK256-NOT:       gpu.all_reduce
// BLOCK256:           %[[R:.+]] = scf.for
// BLOCK256:           enzyme.atomic_rmw addf %[[R]]
// BLOCK256:           gpu.terminator
func.func @nested_reduction_small(%a: memref<4x128x4xf32>, %rows: memref<138xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %c128 = arith.constant 128 : index
  %n = arith.constant 4 : index
  %init = arith.constant 0.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    scf.parallel (%i, %j) = (%c0, %c0) to (%c4, %c128) step (%c1, %c1) {
      %r = scf.parallel (%k) = (%c0) to (%n) step (%c1) init (%init) -> f32 {
        %v = memref.load %a[%i, %j, %k] : memref<4x128x4xf32>
        scf.reduce(%v : f32) {
        ^bb0(%x: f32, %y: f32):
          %s = arith.addf %x, %y : f32
          scf.reduce.return %s : f32
        }
      }
      %row = arith.addi %j, %c5 : index
      %old = enzyme.atomic_rmw addf %r, %rows[%row] monotonic : (f32, memref<138xf32>) -> f32
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// There is less than a warp of outer iterations: the threads share the inner
// loop too, and accumulate on their own.

// BLOCK256-LABEL: func.func @nested_reduction_few(
// BLOCK256:         gpu.launch
// BLOCK256-NOT:       scf.for
// BLOCK256-NOT:       gpu.all_reduce
// BLOCK256:           enzyme.atomic_rmw addf
// BLOCK256:           gpu.terminator
func.func @nested_reduction_few(%a: memref<4x4x4xf32>, %rows: memref<138xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %n = arith.constant 4 : index
  %init = arith.constant 0.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    scf.parallel (%i, %j) = (%c0, %c0) to (%c4, %c4) step (%c1, %c1) {
      %r = scf.parallel (%k) = (%c0) to (%n) step (%c1) init (%init) -> f32 {
        %v = memref.load %a[%i, %j, %k] : memref<4x4x4xf32>
        scf.reduce(%v : f32) {
        ^bb0(%x: f32, %y: f32):
          %s = arith.addf %x, %y : f32
          scf.reduce.return %s : f32
        }
      }
      %row = arith.addi %j, %c5 : index
      %old = enzyme.atomic_rmw addf %r, %rows[%row] monotonic : (f32, memref<138xf32>) -> f32
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// The inner loop is larger than a block: each block reduces a part of it.

// BLOCK256-LABEL: func.func @nested_reduction_large(
// BLOCK256:         gpu.launch
// BLOCK256-SAME:      threads({{.*}}) in ({{.*}} = %c256{{.*}}, {{.*}} = %c1{{.*}}, {{.*}} = %c1{{.*}})
// BLOCK256:           %[[R:.+]] = gpu.all_reduce add
// BLOCK256:           scf.if
// BLOCK256:             enzyme.atomic_rmw addf %[[R]]
// BLOCK256:           gpu.terminator
func.func @nested_reduction_large(%a: memref<4x128x4096xf32>, %rows: memref<138xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %c128 = arith.constant 128 : index
  %n = arith.constant 4096 : index
  %init = arith.constant 0.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    scf.parallel (%i, %j) = (%c0, %c0) to (%c4, %c128) step (%c1, %c1) {
      %r = scf.parallel (%k) = (%c0) to (%n) step (%c1) init (%init) -> f32 {
        %v = memref.load %a[%i, %j, %k] : memref<4x128x4096xf32>
        scf.reduce(%v : f32) {
        ^bb0(%x: f32, %y: f32):
          %s = arith.addf %x, %y : f32
          scf.reduce.return %s : f32
        }
      }
      %row = arith.addi %j, %c5 : index
      %old = enzyme.atomic_rmw addf %r, %rows[%row] monotonic : (f32, memref<138xf32>) -> f32
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// The grid has no dimension left for the part of the inner loop that a block
// does not run, so the inner loop is serialized.

// BLOCK256-LABEL: func.func @nested_reduction_too_many_dims(
// BLOCK256:         gpu.launch
// BLOCK256-NOT:       gpu.all_reduce
// BLOCK256:           scf.for
// BLOCK256:           enzyme.atomic_rmw addf
// BLOCK256:           gpu.terminator
func.func @nested_reduction_too_many_dims(%a: memref<100x128x8x4096xf32>, %rows: memref<100xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c100 = arith.constant 100 : index
  %c128 = arith.constant 128 : index
  %c4096 = arith.constant 4096 : index
  %init = arith.constant 0.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    scf.parallel (%i, %j, %l) = (%c0, %c0, %c0) to (%c100, %c128, %c8) step (%c1, %c1, %c1) {
      %r = scf.parallel (%k) = (%c0) to (%c4096) step (%c1) init (%init) -> f32 {
        %v = memref.load %a[%i, %j, %l, %k] : memref<100x128x8x4096xf32>
        scf.reduce(%v : f32) {
        ^bb0(%x: f32, %y: f32):
          %s = arith.addf %x, %y : f32
          scf.reduce.return %s : f32
        }
      }
      %old = enzyme.atomic_rmw addf %r, %rows[%i] monotonic : (f32, memref<100xf32>) -> f32
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// The inner loop reads the row, which must not change until it is done.

// BLOCK256-LABEL: func.func @nested_reduction_reads_row(
// BLOCK256:         gpu.launch
// BLOCK256-NOT:       gpu.all_reduce
// BLOCK256:           scf.for
// BLOCK256:           enzyme.atomic_rmw addf
// BLOCK256:           gpu.terminator
func.func @nested_reduction_reads_row(%a: memref<100x4096xf32>, %rows: memref<100xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %c4096 = arith.constant 4096 : index
  %init = arith.constant 0.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    scf.parallel (%i) = (%c0) to (%c100) step (%c1) {
      %r = scf.parallel (%k) = (%c0) to (%c4096) step (%c1) init (%init) -> f32 {
        %v = memref.load %a[%i, %k] : memref<100x4096xf32>
        %w = memref.load %rows[%i] : memref<100xf32>
        %p = arith.mulf %v, %w : f32
        scf.reduce(%p : f32) {
        ^bb0(%x: f32, %y: f32):
          %s = arith.addf %x, %y : f32
          scf.reduce.return %s : f32
        }
      }
      %old = enzyme.atomic_rmw addf %r, %rows[%i] monotonic : (f32, memref<100xf32>) -> f32
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// The reduced value is an induction variable of the inner loop, and an index,
// which gpu.all_reduce does not take.

// BLOCK256-LABEL: func.func @nested_reduction_induction_variable(
// BLOCK256:         gpu.launch
// BLOCK256:           %[[K:.+]] = gpu.thread_id x
// BLOCK256:           %[[V:.+]] = arith.index_cast %[[K]] : index to i64
// BLOCK256:           %[[R:.+]] = gpu.all_reduce add %[[V]] uniform
// BLOCK256:           %[[SUM:.+]] = arith.index_cast %[[R]] : i64 to index
// BLOCK256:           enzyme.atomic_rmw addi %[[SUM]]
// BLOCK256:           gpu.terminator
func.func @nested_reduction_induction_variable(%rows: memref<138xindex>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c128 = arith.constant 128 : index
  %c138 = arith.constant 138 : index
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    scf.parallel (%i) = (%c0) to (%c138) step (%c1) {
      %r = scf.parallel (%k) = (%c0) to (%c128) step (%c1) init (%c0) -> index {
        scf.reduce(%k : index) {
        ^bb0(%x: index, %y: index):
          %s = arith.addi %x, %y : index
          scf.reduce.return %s : index
        }
      }
      %old = enzyme.atomic_rmw addi %r, %rows[%i] monotonic : (index, memref<138xindex>) -> index
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}

// Several block sizes give the same blocks: each alternative has one launch.

// ALT-LABEL: func.func @nested_reduction_alternatives(
// ALT:         enzymexla.alternatives
// ALT:           gpu.launch
// ALT-NOT:       gpu.launch
// ALT:           gpu.terminator
// ALT-NOT:       gpu.launch
// ALT:         }, {
func.func @nested_reduction_alternatives(%a: memref<100x40xf32>, %rows: memref<100xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c40 = arith.constant 40 : index
  %c100 = arith.constant 100 : index
  %init = arith.constant 0.000000e+00 : f32
  %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
    scf.parallel (%i) = (%c0) to (%c100) step (%c1) {
      %r = scf.parallel (%k) = (%c0) to (%c40) step (%c1) init (%init) -> f32 {
        %v = memref.load %a[%i, %k] : memref<100x40xf32>
        scf.reduce(%v : f32) {
        ^bb0(%x: f32, %y: f32):
          %s = arith.addf %x, %y : f32
          scf.reduce.return %s : f32
        }
      }
      %old = enzyme.atomic_rmw addf %r, %rows[%i] monotonic : (f32, memref<100xf32>) -> f32
      scf.reduce
    }
    "enzymexla.polygeist_yield"() : () -> ()
  }) : (index, index, index, index, index, index) -> index
  return
}
