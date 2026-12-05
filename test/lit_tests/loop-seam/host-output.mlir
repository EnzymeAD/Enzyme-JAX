// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=4 band=2 protocol=stream" | FileCheck %s --check-prefix=IR
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='carries=true' -o /dev/null | FileCheck %s --check-prefix=MODEL

// The loops print the step count. The print reads no device value, so the
// rewrite replays it in a launch-free copy of the loop that runs afterwards.

module {
  llvm.mlir.global internal constant @fmt("timestep: %i\0A\00") {addr_space = 0 : i32}
  llvm.func @printf(!llvm.ptr, ...) -> i32
  llvm.func @cudaGetLastError() -> i32

  llvm.func @progress(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c15 = arith.constant 15 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %up = affine.load %in[%i * 34 + %j + 1] : memref<?xf32>
          %down = affine.load %in[%i * 34 + %j + 69] : memref<?xf32>
          %left = affine.load %in[%i * 34 + %j + 34] : memref<?xf32>
          %right = affine.load %in[%i * 34 + %j + 36] : memref<?xf32>
          %s0 = arith.addf %up, %down : f32
          %s1 = arith.addf %left, %right : f32
          %s2 = arith.addf %s0, %s1 : f32
          %v = arith.mulf %s2, %quarter : f32
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %out[%i * 34 + %j + 35] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %m = arith.andi %t, %c15 : index
      %due = arith.cmpi eq, %m, %c0 : index
      scf.if %due {
        %f = llvm.mlir.addressof @fmt : !llvm.ptr
        %ti = arith.index_cast %t : index to i32
        %p = llvm.call @printf(%f, %ti) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @progress_checked(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c15 = arith.constant 15 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %up = affine.load %in[%i * 34 + %j + 1] : memref<?xf32>
          %down = affine.load %in[%i * 34 + %j + 69] : memref<?xf32>
          %s0 = arith.addf %up, %down : f32
          %v = arith.mulf %s0, %quarter : f32
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %out[%i * 34 + %j + 35] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %err = llvm.call @cudaGetLastError() : () -> i32
      %m = arith.andi %t, %c15 : index
      %due = arith.cmpi eq, %m, %c0 : index
      scf.if %due {
        %f = llvm.mlir.addressof @fmt : !llvm.ptr
        %ti = arith.index_cast %t : index to i32
        %p = llvm.call @printf(%f, %ti) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @progress_late(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c15 = arith.constant 15 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %up = affine.load %in[%i * 34 + %j + 1] : memref<?xf32>
          %down = affine.load %in[%i * 34 + %j + 69] : memref<?xf32>
          %left = affine.load %in[%i * 34 + %j + 34] : memref<?xf32>
          %right = affine.load %in[%i * 34 + %j + 36] : memref<?xf32>
          %s0 = arith.addf %up, %down : f32
          %s1 = arith.addf %left, %right : f32
          %s2 = arith.addf %s0, %s1 : f32
          %v = arith.mulf %s2, %quarter : f32
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %out[%i * 34 + %j + 35] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %due = arith.cmpi ugt, %t, %c15 : index
      scf.if %due {
        %f = llvm.mlir.addressof @fmt : !llvm.ptr
        %ti = arith.index_cast %t : index to i32
        %p = llvm.call @printf(%f, %ti) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @progress_phase(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c15 = arith.constant 15 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %up = affine.load %in[%i * 34 + %j + 1] : memref<?xf32>
          %down = affine.load %in[%i * 34 + %j + 69] : memref<?xf32>
          %left = affine.load %in[%i * 34 + %j + 34] : memref<?xf32>
          %right = affine.load %in[%i * 34 + %j + 36] : memref<?xf32>
          %s0 = arith.addf %up, %down : f32
          %s1 = arith.addf %left, %right : f32
          %s2 = arith.addf %s0, %s1 : f32
          %v = arith.mulf %s2, %quarter : f32
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %out[%i * 34 + %j + 35] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %c3 = arith.constant 3 : index
      %m = arith.remui %t, %c16 : index
      %due = arith.cmpi eq, %m, %c3 : index
      scf.if %due {
        %f = llvm.mlir.addressof @fmt : !llvm.ptr
        %ti = arith.index_cast %t : index to i32
        %p = llvm.call @printf(%f, %ti) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// FACTS:      loop-seam: @progress loop 0 (scf.for)
// FACTS-NEXT:   form: for, logical iterations per host iteration: 1
// FACTS-NEXT:   error checks: 0
// FACTS-NEXT:   host output: 1 call(s), run again in order after the rewritten loop

// Deferring this error check would change what prints before a failure.
// FACTS:      loop-seam: @progress_checked loop 0 (scf.for)
// FACTS-NEXT:   rejected: host work in the loop body outside the launches: llvm.call @printf

// IR-LABEL: llvm.func @progress
// IR:         scf.if
// IR:           scf.for
// IR-NOT:         llvm.call @printf
// IR:             "enzymexla.gpu_wrapper"
// The replay loop carries the original iterator arguments.
// IR:           scf.for {{.+}} iter_args
// IR-NOT:         "enzymexla.gpu_wrapper"
// IR:             llvm.call @printf
// IR-NOT:         llvm.call @printf
// IR:         } else {
// IR:           scf.for
// IR:             "enzymexla.gpu_wrapper"
// IR:             llvm.call @printf
// IR:         } {loop_seam.candidate = "L2 slabs of 4 rows, band 2, backpressure 0, stream"}

// Masks and remainders give a period and phase; other predicates do not.
// MODEL-LABEL: loop-seam: @progress loop 0
// MODEL:         event e0 host output on host values, after iteration t when t % 16 == 0 (run again after the loop)
// MODEL-LABEL: loop-seam: @progress_late loop 0
// MODEL:         event e0 host output on host values, after the iterations where its condition on host values holds (run again after the loop)
// MODEL-LABEL: loop-seam: @progress_phase loop 0
// MODEL:         event e0 host output on host values, after iteration t when t % 16 == 3 (run again after the loop)
