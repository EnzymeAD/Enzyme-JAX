// RUN: not enzymexlamlir-opt %s --loop-seam="construction=R k=2 tile=0" -o /dev/null 2>&1 | FileCheck %s --check-prefix=TILE
// RUN: not enzymexlamlir-opt %s --loop-seam="capture-after=-2" -o /dev/null 2>&1 | FileCheck %s --check-prefix=CAPTURE
// RUN: not enzymexlamlir-opt %s --loop-seam="horizon=-1" -o /dev/null 2>&1 | FileCheck %s --check-prefix=HORIZON
// RUN: not enzymexlamlir-opt %s --loop-seam="plain-bands=sometimes" -o /dev/null 2>&1 | FileCheck %s --check-prefix=PLAIN
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=0"' -o /dev/null | FileCheck %s --check-prefix=PLAN

// Options are checked before candidates are derived; a tile extent of 0 would
// otherwise make choosing threads per block divide by 0 passes.

module {
  llvm.func @scale(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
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
          %m = arith.mulf %l, %half : f32
          affine.store %m, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// TILE: error: loop-seam: every tile extent must be between 1 and 1048576, not 0
// CAPTURE: error: loop-seam: capture-after must be between -1 and 9223372036854775807, not -2
// HORIZON: error: loop-seam: horizon must be between 0 and 1048576, not -1
// PLAIN: error: loop-seam: plain-bands must be auto, whole or slabs, not sometimes
// PLAN: plan: cannot read 'construction=R k=2 tile=0': every tile extent must be between 1 and 1048576, not 0
