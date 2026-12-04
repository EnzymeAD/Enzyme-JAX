// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s

// Report why each unsupported loop is rejected.

module {
  llvm.func @printf(!llvm.ptr, ...) -> i32
  llvm.mlir.global internal constant @fmt("step %f\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal @last(0.0 : f32) {addr_space = 0 : i32} : f32

  // The printed value is loaded from host memory, not known to stay fixed.
  llvm.func @host_print(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c8, %c1, %c1) ({
        affine.parallel (%i) = (0) to (8) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %x = affine.load %in[%i] : memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %x, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %fmt = llvm.mlir.addressof @fmt : !llvm.ptr
      %lastp = llvm.mlir.addressof @last : !llvm.ptr
      %v = llvm.load %lastp : !llvm.ptr -> f32
      %d = llvm.fpext %v : f32 to f64
      %p = llvm.call @printf(%fmt, %d) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, f64) -> i32
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @in_launch_race(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c8, %c1, %c1) ({
        affine.parallel (%i) = (0) to (8) {
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %x = affine.load %out[%i + 1] : memref<?xf32>
          affine.store %x, %out[%i] : memref<?xf32>
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %y = affine.load %in[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @no_exchange(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %steps = arith.index_cast %n : i64 to index
    scf.for %t = %c0 to %steps step %c1 {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c8, %c1, %c1) ({
        affine.parallel (%i) = (0) to (8) {
          %in = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xf32>
          %x = affine.load %in[%i] : memref<?xf32>
          %out = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xf32>
          affine.store %x, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
    }
    llvm.return
  }

  llvm.func @same_start(%n: i64, %a: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %a) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c8, %c1, %c1) ({
        affine.parallel (%i) = (0) to (8) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %x = affine.load %in[%i] : memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %x, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// CHECK:      loop-seam: @host_print loop 0 (scf.for)
// CHECK-NEXT:   rejected: host work in the loop body outside the launches: llvm.load
// CHECK:      loop-seam: @in_launch_race loop 0 (scf.for)
// CHECK-NEXT:   rejected: instances of one launch touch bytes that another instance of it writes
// CHECK:      loop-seam: @no_exchange loop 0 (scf.for)
// CHECK-NEXT:   rejected: the body does not exchange two buffers between runs of its kernel sequence
// CHECK:      loop-seam: @same_start loop 0 (scf.for)
// CHECK-NEXT:   rejected: the exchanged buffers start as the same pointer
