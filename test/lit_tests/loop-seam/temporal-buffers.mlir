// RUN: enzymexlamlir-opt %s --loop-seam="construction=R k=2 tile=8 threads=8" | FileCheck %s
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis="candidates=true" -o /dev/null | FileCheck %s --check-prefix=FACTS

// An R band's level j reads unwritten slots at parity p from the buffer for
// version t0 + j - 1 + p. Here dst[i + 100] has parity 1.

module {
  // dst[i + 1] = 0.5 * (src[i] + src[i + 2]) + dst[i + 100]
  llvm.func @unwritten(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 2] : memref<?xf32>
          %x = affine.load %out[%i + 100] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %m = arith.mulf %s, %half : f32
          %v = arith.addf %m, %x : f32
          affine.store %v, %out[%i + 1] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  // dst[i] = 0.5 * src[i], and src[i] = 0.
  llvm.func @in_place(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %m = arith.mulf %l, %half : f32
          affine.store %m, %out[%i] : memref<?xf32>
          affine.store %zero, %in[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// CHECK-LABEL: llvm.func @unwritten
// CHECK:         scf.for
// The band takes its input, its output, then the buffers for t0 and t0 + 1.
// CHECK:           %[[IN:.+]] = llvm.select %{{.+}}, %arg1, %arg2
// CHECK:           %[[OUT:.+]] = llvm.select %{{.+}}, %arg1, %arg2
// CHECK:           %[[U0:.+]] = llvm.select %{{.+}}, %arg1, %arg2
// CHECK:           %[[U1:.+]] = llvm.select %{{.+}}, %arg1, %arg2
// CHECK:           "enzymexla.gpu_wrapper"
// Level 1 reads src from IN or U0, and dst[i + 100] from U1.
// CHECK:             "enzymexla.pointer2memref"(%[[IN]])
// CHECK:             "enzymexla.pointer2memref"(%[[U0]])
// CHECK:             "enzymexla.pointer2memref"(%[[IN]])
// CHECK:             "enzymexla.pointer2memref"(%[[U0]])
// CHECK:             "enzymexla.pointer2memref"(%[[U1]])
// CHECK:             "enzymexla.barrier"
// Level 2 swaps U0 and U1.
// CHECK:             "enzymexla.pointer2memref"(%[[U1]])
// CHECK:             "enzymexla.pointer2memref"(%[[U1]])
// CHECK:             "enzymexla.pointer2memref"(%[[U0]])
// CHECK:             %[[DST:.+]] = "enzymexla.pointer2memref"(%[[OUT]])
// CHECK:             memref.store %{{.+}}, %[[DST]]
// CHECK:         {loop_seam.candidate = "R k=2 tile 8 threads 8"}

// FACTS:      loop-seam: @unwritten loop 0 (scf.for)
// FACTS:        state reads: 2 from a write one iteration back, 1 of slots no iteration writes, 0 not forwardable
// FACTS:      loop-seam: @in_place loop 0 (scf.for)
// FACTS:        no legal R: R k=2 tile 32 threads 32: R needs every state write to go to the buffer the iteration does not read its version from
