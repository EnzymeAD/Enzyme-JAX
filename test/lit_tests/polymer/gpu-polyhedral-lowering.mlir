// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(gpu-polyhedral-opt{block-size-x=16 block-size-y=16 tile-size=16},lower-affine,convert-parallel-to-gpu1,gpu-kernel-outlining,convert-parallel-to-gpu2{backend=cuda})" | FileCheck %s

module {
  func.func @matmul_e2e(%A: memref<64x64xf32>, %B: memref<64x64xf32>, %C: memref<64x64xf32>) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
      affine.for %i = 0 to 64 {
        affine.for %j = 0 to 64 {
          affine.for %k = 0 to 64 {
            %a = affine.load %A[%i, %k] : memref<64x64xf32>
            %b = affine.load %B[%k, %j] : memref<64x64xf32>
            %c = affine.load %C[%i, %j] : memref<64x64xf32>
            %prod = arith.mulf %a, %b : f32
            %sum = arith.addf %c, %prod : f32
            affine.store %sum, %C[%i, %j] : memref<64x64xf32>
          }
        }
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index
    return
  }
}

// CHECK-LABEL: func.func @matmul_e2e
// CHECK-DAG: %[[C4:.+]] = arith.constant 4 : index
// CHECK-DAG: %[[C16:.+]] = arith.constant 16 : index
// CHECK-DAG: %[[C1:.+]] = arith.constant 1 : index
// CHECK: gpu.launch_func @{{.+}} blocks in (%[[C4]], %[[C4]], %[[C1]]) threads in (%[[C16]], %[[C16]], %[[C1]])
// CHECK: gpu.module
// CHECK: gpu.func @{{.+}} kernel
// CHECK-DAG: gpu.block_id x
// CHECK-DAG: gpu.block_id y
// CHECK-DAG: gpu.thread_id x
// CHECK-DAG: gpu.thread_id y
// CHECK: scf.for
// CHECK: scf.for
