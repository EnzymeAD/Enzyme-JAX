// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis="candidates=true" -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=R k=2 tile=8 threads=8" | FileCheck %s

// R recreates a view for each access it remaps, so a view used any other way,
// here yielded by a branch, has no counterpart.

module {
  llvm.func @yields_view(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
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
          %first = arith.cmpi eq, %i, %c0 : index
          %selected = scf.if %first -> (memref<?xf32>) {
            scf.yield %in : memref<?xf32>
          } else {
            scf.yield %out : memref<?xf32>
          }
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 2] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %m = arith.mulf %s, %half : f32
          affine.store %m, %out[%i + 1] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// FACTS:      loop-seam: @yields_view loop 0 (scf.for)
// FACTS:        no legal R: R k=2 tile 32 threads 32: R needs memory views to be used only by loads and stores

// The original loop remains unchanged.
// CHECK-LABEL: llvm.func @yields_view
// CHECK:         scf.for
// CHECK-COUNT-1:   enzymexla.gpu_wrapper
// CHECK-NOT:       enzymexla.gpu_wrapper
