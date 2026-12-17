// RUN: enzymexlamlir-opt %s --loop-seam="construction=G slab-rows=16" | FileCheck %s

// Rewrites that refer to values outside the loop they replace.

module {
  llvm.func @two_loops(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %half = arith.constant 5.000000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c64, %c1, %c1, %c64, %c1, %c1) ({
        affine.parallel (%y, %x) = (0, 0) to (64, 64) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%y * 66 + %x + 1] : memref<?xf32>
          %h = affine.load %in[%y * 66 + %x + 133] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%y * 66 + %x + 67] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %r2:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %r#0, %dst = %r#1) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c64, %c1, %c1, %c64, %c1, %c1) ({
        affine.parallel (%y, %x) = (0, 0) to (64, 64) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%y * 66 + %x + 66] : memref<?xf32>
          %h = affine.load %in[%y * 66 + %x + 68] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%y * 66 + %x + 67] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @in_loop_trip_count(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %half = arith.constant 5.000000e-01 : f32
    %r = scf.while (%i = %c0_i32) : (i32) -> i32 {
      %c6_i32 = arith.constant 6 : i32
      %w0 = "enzymexla.gpu_wrapper"(%c64, %c1, %c1, %c64, %c1, %c1) ({
        affine.parallel (%r, %x) = (0, 0) to (64, 64) {
          %in = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%r * 66 + %x + 1] : memref<?xf32>
          %h = affine.load %in[%r * 66 + %x + 133] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%r * 66 + %x + 67] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %w1 = "enzymexla.gpu_wrapper"(%c64, %c1, %c1, %c64, %c1, %c1) ({
        affine.parallel (%r, %x) = (0, 0) to (64, 64) {
          %in = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%r * 66 + %x + 1] : memref<?xf32>
          %h = affine.load %in[%r * 66 + %x + 133] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%r * 66 + %x + 67] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %next = arith.addi %i, %c1_i32 : i32
      %more = arith.cmpi ne, %next, %c6_i32 : i32
      scf.condition(%more) %next : i32
    } do {
    ^bb0(%i: i32):
      scf.yield %i : i32
    }
    llvm.return
  }
}

// Each loop is recovered right before its rewrite, so both paths of the second
// rewrite start from the first rewrite's results, not the first source loop's.
// CHECK-LABEL: llvm.func @two_loops
// CHECK:         %[[FIRST:.+]]:2 = scf.if %{{.+}} -> (!llvm.ptr, !llvm.ptr) {
// CHECK:         } {loop_seam.candidate = "G slabs of 16 rows"}
// CHECK:         llvm.ptrtoint %[[FIRST]]#0
// CHECK:         llvm.ptrtoint %[[FIRST]]#1
// CHECK:         scf.if %{{.+}} -> (!llvm.ptr, !llvm.ptr) {
// CHECK:           llvm.select %{{.+}}, %[[FIRST]]#0, %[[FIRST]]#1
// CHECK:         } else {
// CHECK:           scf.for {{.+}} iter_args(%{{.+}} = %[[FIRST]]#0, %{{.+}} = %[[FIRST]]#1)
// CHECK:         } {loop_seam.candidate = "G slabs of 16 rows"}

// The trip count constant, defined inside the loop, is recreated outside it.
// CHECK-LABEL: llvm.func @in_loop_trip_count
// CHECK:         %[[TC:.+]] = arith.constant 6 : i32
// CHECK:         arith.index_castui %[[TC]] : i32 to index
// CHECK:         scf.if
// CHECK:           arith.subi %[[TC]], %{{.+}} : i32
// CHECK:         } else {
// CHECK:           scf.while
// CHECK:         } {loop_seam.candidate = "G slabs of 16 rows"}
