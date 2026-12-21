// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu2)" | FileCheck %s

// A reduction across the threads of a block is lowered to shuffles that keep
// their partial results in shared memory: a global of the GPU module, as the
// lowering to LLVM takes shared memory, not a workgroup attribution.

// CHECK:       gpu.module @main_kernel
// CHECK:         memref.global @[[SHARED:.+]] : memref<32xf32, 3> = uninitialized
// CHECK:         gpu.func @main_kernel(%[[M:.+]]: memref<f32>) kernel
// CHECK-NOT:       workgroup
// CHECK:           memref.get_global @[[SHARED]] : memref<32xf32, 3>
// CHECK:           gpu.shuffle xor
// CHECK:           gpu.barrier
// CHECK-NOT:       gpu.all_reduce
// CHECK:           enzyme.atomic_rmw addf %{{.+}}, %[[M]][] monotonic
module attributes {gpu.container_module} {
  func.func @main(%m: memref<f32>) {
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %0 = "enzymexla.gpu_error"() ({
      gpu.launch_func @main_kernel::@main_kernel blocks in (%c1, %c1, %c1) threads in (%c32, %c1, %c1) args(%m : memref<f32>)
      "enzymexla.polygeist_yield"() : () -> ()
    }) : () -> index
    return
  }
  gpu.module @main_kernel attributes {dlti.dl_spec = #dlti.dl_spec<index = 64 : i64>} {
    gpu.func @main_kernel(%m: memref<f32>) kernel attributes {known_block_size = array<i32: 32, 1, 1>, known_grid_size = array<i32: 1, 1, 1>} {
      %c0 = arith.constant 0 : index
      %v = arith.constant 1.000000e+00 : f32
      %r = gpu.all_reduce add %v uniform {
      } : (f32) -> f32
      %tid = gpu.thread_id x
      %leader = arith.cmpi eq, %tid, %c0 : index
      scf.if %leader {
        %old = enzyme.atomic_rmw addf %r, %m[] monotonic : (f32, memref<f32>) -> f32
      }
      gpu.return
    }
  }
}
