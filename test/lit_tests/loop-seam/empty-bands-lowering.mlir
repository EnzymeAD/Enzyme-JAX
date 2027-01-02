// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(loop-seam{backend=cuda construction=R k=2 tile=8,4,1 threads=32},lower-affine,convert-parallel-to-gpu1,symbol-dce,gpu-kernel-outlining,canonicalize-parallel{parallel=false},symbol-dce,convert-parallel-to-gpu2{emitGPUKernelLaunchBounds=true backend=cuda})" | FileCheck %s

// The GPU passes lower R at k = 2. T steps run (T - 1) / 2 bands, rounded down
// to even, so T = 2 runs none and T = 5 runs two. Loop-seam drops the empty
// band loop, since outlining it would leave a gpu.module with no target.

module {
  llvm.func @none(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c32 = arith.constant 32 : index
    %steps = arith.constant 2 : index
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
  llvm.func @some(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c32 = arith.constant 32 : index
    %steps = arith.constant 5 : index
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

// CHECK-LABEL: llvm.func @none(
// CHECK-NOT: blocks in (%c4, %c2, %c4)
// CHECK-NOT: gpu.module @{{[a-z_0-9]+}} {{(attributes )?}}{

// CHECK-LABEL: llvm.func @some(
// CHECK: scf.for %{{.*}} = %c0 to %c2 step
// CHECK: gpu.launch_func @some_kernel::@some_kernel blocks in (%c4, %c2, %c4)
// CHECK-NOT: gpu.module @{{[a-z_0-9]+}} {{(attributes )?}}{
