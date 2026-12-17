// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G slab-rows=4" --canonicalize | FileCheck %s --check-prefix=IR

module {
  llvm.func @zero_trip(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %lb = arith.constant 9223372036854775807 : index
    %ub = arith.constant -9223372036854775808 : index
    %step = arith.constant 1 : index
    %r:2 = scf.for %i = %lb to %ub step %step iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c1, %c1, %c1) ({
        affine.parallel (%x) = (0) to (8) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %in[%x] : memref<?xi32>
          affine.store %v, %out[%x] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @integer_iv(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %lb = arith.constant 0 : i64
    %ub = arith.constant 16 : i64
    %step = arith.constant 1 : i64
    %r:2 = scf.for %i = %lb to %ub step %step iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) : i64 {
      %w = "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c1, %c1, %c1) ({
        affine.parallel (%x) = (0) to (8) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %in[%x] : memref<?xi32>
          affine.store %v, %out[%x] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @strided(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %lb = arith.constant 0 : index
    %ub = arith.constant 16 : index
    %step = arith.constant 1 : index
    %r:2 = scf.for %i = %lb to %ub step %step iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c1, %c1, %c1) ({
        affine.parallel (%x) = (0) to (8) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32, strided<[2]>>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32, strided<[2]>>
          %v = affine.load %in[%x] : memref<?xi32, strided<[2]>>
          affine.store %v, %out[%x] : memref<?xi32, strided<[2]>>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @physical_tid(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %lb = arith.constant 0 : index
    %ub = arith.constant 16 : index
    %step = arith.constant 1 : index
    %r:2 = scf.for %i = %lb to %ub step %step iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c1, %c1, %c1) ({
        affine.parallel (%x) = (0) to (8) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %in[%x] : memref<?xi32>
          %tid = nvvm.read.ptx.sreg.tid.x : i32
          %s = arith.addi %v, %tid : i32
          affine.store %s, %out[%x] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// The signed loop is empty though ub - lb wraps to one.
// IR-LABEL: llvm.func @zero_trip
// IR-NEXT: llvm.return

// FACTS: loop-seam: @integer_iv
// FACTS-NEXT: rejected: scf.for needs an index induction variable
// IR-LABEL: llvm.func @integer_iv
// IR: scf.for {{.*}} : i64

// FACTS: loop-seam: @strided
// FACTS-NEXT: rejected: a kernel accesses memory through an unsupported view
// FACTS: loop-seam: @physical_tid
// FACTS-NEXT: rejected: a kernel uses a target-dependent operation: nvvm.read.ptx.sreg.tid.x
