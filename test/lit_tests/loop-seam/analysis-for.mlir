// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s

// Each of the four reads has a producer one iteration back, even where a cell
// next to the ring reads a ring slot that is never written.

module {
  // Four-point average over the 16 x 32 interior of an 18 x 34 grid.
  llvm.func @gather_steps(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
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
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// CHECK:      loop-seam: @gather_steps loop 0 (scf.for)
// CHECK-NEXT:   form: for, logical iterations per host iteration: 1
// CHECK-NEXT:   error checks: 0
// CHECK-NEXT:   state: buffer 0 = argument 1, buffer 1 = argument 2
// CHECK-NEXT:   kernel 0: domain [16, 32], launch (16, 1, 1) x (32, 1, 1), pointwise
// CHECK-NEXT:     read state[t] f32 bytes = 136*i0 + 4*i1 + 4
// CHECK-NEXT:     read state[t] f32 bytes = 136*i0 + 4*i1 + 276
// CHECK-NEXT:     read state[t] f32 bytes = 136*i0 + 4*i1 + 136
// CHECK-NEXT:     read state[t] f32 bytes = 136*i0 + 4*i1 + 144
// CHECK-NEXT:     write state[t+1] f32 bytes = 136*i0 + 4*i1 + 140
// CHECK-NEXT:   flow kernel 0 -> kernel 0, distance 1, outer offsets [-1, 1], 4 translations
// CHECK-NEXT:   anti kernel 0 -> kernel 0, distance 1, outer offsets [-1, 1], 4 translations
// CHECK-NEXT:   output kernel 0 -> kernel 0, distance 2, outer offsets [0, 0], 1 translations
// CHECK-NEXT:   state reads: 4 from a write one iteration back, 0 of slots no iteration writes, 0 not forwardable
// CHECK-NEXT:   radius: [1, 1]
// CHECK-NEXT:   state writes injective and unconditional: yes
// CHECK-NEXT:   replayable from a checkpoint of the buffer holding version t: yes
// CHECK-NEXT:   writes the same bytes every iteration: yes
// CHECK-NEXT:   bytes of base 0: [4, 2444)
// CHECK-NEXT:   bytes of base 1: [4, 2444)
// CHECK-NEXT:   bases disjoint: checked at run time
