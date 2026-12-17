// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s

// Kernel 1 runs a loop per instance. Its load offsets use the loop index, so
// they count as not linear, but the estimates still use the index (j), with
// its step count averaged over lanes (4 here). An instance counts the loop, 7
// operations in each of its 4 steps and the 3 after it.

module {
  llvm.func @row_partials(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr,
                          %part: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c128, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 128) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %up = affine.load %in[%i * 130 + %j + 1] : memref<?xf32>
          %down = affine.load %in[%i * 130 + %j + 261] : memref<?xf32>
          %left = affine.load %in[%i * 130 + %j + 130] : memref<?xf32>
          %right = affine.load %in[%i * 130 + %j + 132] : memref<?xf32>
          %s0 = arith.addf %up, %down : f32
          %s1 = arith.addf %left, %right : f32
          %s2 = arith.addf %s0, %s1 : f32
          %v = arith.mulf %s2, %quarter : f32
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %out[%i * 130 + %j + 131] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %p = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %l) = (0, 0) to (16, 32) {
          %sum = affine.parallel (%x) = (0) to (-(%l floordiv 32) + 4) reduce ("addf") -> (f32) {
            %nw = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
            %v1 = affine.load %nw[%i * 130 + %l + %x * 32 + 131] : memref<?xf32>
            %od = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
            %v0 = affine.load %od[%i * 130 + %l + %x * 32 + 131] : memref<?xf32>
            %d = arith.subf %v1, %v0 : f32
            %sq = arith.mulf %d, %d : f32
            affine.yield %sq : f32
          }
          %pt = "enzymexla.pointer2memref"(%part) : (!llvm.ptr) -> memref<?xf32>
          affine.store %sum, %pt[%i * 32 + %l] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// CHECK:      loop-seam: @row_partials loop 0 (scf.for)
// CHECK:        kernel 0: domain [16, 128], launch (16, 1, 1) x (128, 1, 1), pointwise
// CHECK:        kernel 1: domain [16, 32], launch (16, 1, 1) x (32, 1, 1), not pointwise (affine.parallel), 32 operations per instance with its loops
// CHECK-NEXT:     read state[t+1] f32 (not linear; with its loops, bytes = 520*i0 + 4*i1 + 128*j0 + 524, j over 4 steps) conditional, runs 4 times per instance
// CHECK-NEXT:     read state[t] f32 (not linear; with its loops, bytes = 520*i0 + 4*i1 + 128*j0 + 524, j over 4 steps) conditional, runs 4 times per instance
// CHECK-NEXT:     write base {{[0-9]+}} f32 bytes = 128*i0 + 4*i1 + 0
