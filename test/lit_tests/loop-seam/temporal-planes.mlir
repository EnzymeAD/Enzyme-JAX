// RUN: enzymexlamlir-opt %s --loop-seam="construction=R k=2 tile=8,4,1 threads=32" | FileCheck %s

// The kernel's outer IV merges 4 planes of 6 rows, so R's cell space is (x,
// row in plane, plane). A plane's second 4-row tile reaches 2 rows into the
// next plane, and only the block whose tile holds a cell stores it.

module {
  llvm.func @planes(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c32 = arith.constant 32 : index
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c6, %c4, %c1, %c32, %c1, %c1) ({
        %q = arith.constant 2.500000e-01 : f32
        affine.parallel (%y, %x) = (0, 0) to (24, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %n0 = affine.load %in[%y * 34 + %x + 1] : memref<?xf32>
          %s0 = affine.load %in[%y * 34 + %x + 69] : memref<?xf32>
          %w0 = affine.load %in[%y * 34 + %x + 34] : memref<?xf32>
          %e0 = affine.load %in[%y * 34 + %x + 36] : memref<?xf32>
          %a0 = arith.addf %n0, %s0 : f32
          %a1 = arith.addf %a0, %w0 : f32
          %a2 = arith.addf %a1, %e0 : f32
          %v = arith.mulf %a2, %q : f32
          affine.store %v, %out[%y * 34 + %x + 35] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// CHECK-LABEL: llvm.func @planes
// CHECK:           "enzymexla.gpu_wrapper"(%c4{{.*}}, %c2{{.*}}, %c4{{.*}}, %c32
// CHECK:             affine.parallel (%{{.+}}) = (0) to (32) {
// The constant defined outside the parallel loop is cloned into the kernel.
// CHECK:               %[[Q:.+]] = arith.constant 2.500000e-01 : f32
// CHECK:               "enzymexla.barrier"
// The core level bounds the flat row (24), row in plane (6) and plane (4).
// CHECK:               scf.for
// CHECK:                 arith.cmpi slt, %{{.+}}, %c24_i32
// CHECK:                 arith.cmpi slt, %{{.+}}, %c6_i32_{{[0-9]+}} : i32
// CHECK:                 arith.cmpi slt, %{{.+}}, %c4_i32_{{[0-9]+}} : i32
// CHECK:                 scf.if
// CHECK:                   arith.mulf %{{.+}}, %[[Q]] : f32
// CHECK:                   memref.store
// CHECK:         {loop_seam.candidate = "R k=2 tile 8x4x1 threads 32"}
