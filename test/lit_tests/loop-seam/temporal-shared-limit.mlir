// RUN: enzymexlamlir-opt %s --loop-seam="backend=cuda construction=R k=2 tile=64,16,16 threads=1024 verbose=true" 2>&1 | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt %s --loop-seam="backend=rocm construction=R k=2 tile=64,16,16 threads=1024 verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=ROCM

// The 66 x 18 x 18 level-1 box needs 85536 bytes per block. CUDA allows dynamic
// shared memory up to 99 KiB on sm_120; other backends keep the 48 KiB limit.

module {
  llvm.func @large(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %w7 = arith.constant 0.142857149 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c256, %c256, %c1, %c256, %c1, %c1) ({
        affine.parallel (%y, %x) = (0, 0) to (65536, 256) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %c = affine.load %in[%y * 258 + %x + 66307] : memref<?xf32>
          %xm = affine.load %in[%y * 258 + %x + 66306] : memref<?xf32>
          %xp = affine.load %in[%y * 258 + %x + 66308] : memref<?xf32>
          %ym = affine.load %in[%y * 258 + %x + 66049] : memref<?xf32>
          %yp = affine.load %in[%y * 258 + %x + 66565] : memref<?xf32>
          %zm = affine.load %in[%y * 258 + %x + 259] : memref<?xf32>
          %zp = affine.load %in[%y * 258 + %x + 132355] : memref<?xf32>
          %s0 = arith.addf %c, %xm : f32
          %s1 = arith.addf %s0, %xp : f32
          %s2 = arith.addf %s1, %ym : f32
          %s3 = arith.addf %s2, %yp : f32
          %s4 = arith.addf %s3, %zm : f32
          %s5 = arith.addf %s4, %zp : f32
          %v = arith.mulf %s5, %w7 : f32
          affine.store %v, %out[%y * 258 + %x + 66307] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// CUDA: remark: loop-seam: built R k=2 tile 64x16x16 threads 1024
// CUDA-LABEL: llvm.func @large
// CUDA:         memref.alloca() alignment = 4 : memref<21384xf32>

// ROCM: remark: loop-seam: no candidate beats the original; R k=2 tile 64x16x16 threads 1024: the tile keeps 85536 bytes of intermediate state per block, more than 49152
