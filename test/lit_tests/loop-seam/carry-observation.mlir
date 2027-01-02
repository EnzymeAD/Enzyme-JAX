// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam='construction=G slab-rows=4' | FileCheck %s --check-prefix=GLOBAL
// RUN: enzymexlamlir-opt %s --loop-seam='construction=L2 slab-rows=4 band=2 protocol=stream' | FileCheck %s --check-prefix=STREAM
// RUN: enzymexlamlir-opt %s --loop-seam='construction=R k=2 tile=8,2 threads=32' | FileCheck %s --check-prefix=R2
// RUN: enzymexlamlir-opt %s --loop-seam='construction=R k=3 tile=8,2 threads=32' | FileCheck %s --check-prefix=R3
// RUN: enzymexlamlir-opt %s --loop-seam='construction=L2 slab-rows=4 band=2 protocol=graph verbose=true' -o /dev/null 2>&1 | FileCheck %s --check-prefix=GRAPH
// RUN: env POLYGEIST_GPU_KERNEL_BLOCK_SIZE=32 enzymexlamlir-opt %s --pass-pipeline='builtin.module(loop-seam{construction=R k=2 tile=8,2 threads=32},lower-affine,convert-parallel-to-gpu1,symbol-dce,gpu-kernel-outlining,canonicalize-parallel{parallel=false},symbol-dce,convert-parallel-to-gpu2{backend=cuda},lower-affine,parallel-serialization,canonicalize,hoist-allocas,convert-polygeist-to-llvm{backend=cuda},strip-gpu-info,enzymexla-gpu-module-to-binary{format=isa})' | FileCheck %s --check-prefix=CUDA

// Both loops run one update; only @periodic_readback copies a cell of every
// fourth version to the host. The run-time step count allows a partial period.
module {
  llvm.func @exit_only(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.0e-1 : f32
    %zero = arith.constant 0.0e+0 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %x = affine.load %in[%i * 32 + %j] : memref<?xf32>
          %y = arith.mulf %x, %half : f32
          affine.store %y, %out[%i * 32 + %j] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_80"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %seen = memref.load %host[%c0] : memref<1xf32>
    llvm.return %seen : f32
  }

  llvm.func @periodic_readback(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.0e-1 : f32
    %zero = arith.constant 0.0e+0 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %x = affine.load %in[%i * 32 + %j] : memref<?xf32>
          %y = arith.mulf %x, %half : f32
          affine.store %y, %out[%i * 32 + %j] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_80"} : (index, index, index, index, index, index) -> index
      %phase = arith.remui %t, %c4 : index
      %observe = arith.cmpi eq, %phase, %c3 : index
      scf.if %observe {
        %from = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy %host, %from, %c4 : memref<1xf32>, memref<?xf32, 1>
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %seen = memref.load %host[%c0] : memref<1xf32>
    llvm.return %seen : f32
  }
}

// FACTS-LABEL: loop-seam: @exit_only
// FACTS:       state reads: 1 from a write one iteration back
// FACTS-NOT:   host readback
// FACTS-LABEL: loop-seam: @periodic_readback
// FACTS:       carry use: host readback of the updated state (4 bytes), every 4 logical iterations
// FACTS:       state reads: 1 from a write one iteration back

// GLOBAL-LABEL: llvm.func @periodic_readback
// GLOBAL:       "enzymexla.gpu_wrapper"
// GLOBAL:       enzymexla.memcpy
// GLOBAL:       loop_seam.candidate = "G slabs of 4 rows"

// STREAM-LABEL: llvm.func @periodic_readback
// STREAM:       "enzymexla.gpu_wrapper"
// STREAM:       enzymexla.memcpy
// STREAM:       loop_seam.candidate = "L2 slabs of 4 rows, band 2, backpressure 0, stream"

// R2-LABEL: llvm.func @exit_only
// R2:       enzymexla.barrier
// R2-NOT:   enzymexla.memcpy
// R2:       loop_seam.candidate = "R k=2 tile 8x2 threads 32"
// R2-LABEL: llvm.func @periodic_readback
// R2:       %[[HOST:.*]] = memref.alloca() : memref<1xf32>
// R2:       scf.for
// R2:       llvm.select
// R2:       %[[BAND_OUT:.*]] = llvm.select
// R2:       "enzymexla.barrier"
// R2:       %[[DEVICE_VIEW:.*]] = "enzymexla.pointer2memref"(%[[BAND_OUT]]) : (!llvm.ptr) -> memref<?xf32>
// R2:       memref.store %{{.+}}, %[[DEVICE_VIEW]][
// R2:       %[[READBACK_VIEW:.*]] = "enzymexla.pointer2memref"(%[[BAND_OUT]]) : (!llvm.ptr) -> memref<?xf32, 1>
// R2:       enzymexla.memcpy %[[HOST]], %[[READBACK_VIEW]],
// The source tail also does its scheduled readbacks, and the exit state is
// rebuilt without repeating the last one.
// R2:       scf.for
// R2:       "enzymexla.gpu_wrapper"
// R2:       enzymexla.memcpy %[[HOST]],
// R2-NOT:   enzymexla.memcpy
// R2:       scf.for {{.*}} iter_args
// R2:       enzymexla.memcpy %[[HOST]],
// R2-NOT:   enzymexla.memcpy
// R2:       loop_seam.candidate = "R k=2 tile 8x2 threads 32"

// At k = 3 a 4-step cycle is a band of 3, one source iteration, and a readback
// of the buffer it wrote. Steps after the last whole cycle have no readback.
// R3-LABEL: llvm.func @periodic_readback
// R3:       %[[CYCLES:.+]] = arith.divui %{{.+}}, %c4{{(_[0-9]+)?}} : index
// R3:       scf.for %{{.+}} = %{{.+}} to %[[CYCLES]] step
// R3:       scf.for %{{.+}} = %{{.+}} to %c1{{(_[0-9]+)?}} step
// R3:       "enzymexla.barrier"
// R3:       "enzymexla.barrier"
// R3-NOT:   "enzymexla.barrier"
// R3:       "enzymexla.gpu_wrapper"(%c16,
// R3:       enzymexla.memcpy
// R3:       arith.divui %{{.+}}, %c3{{(_[0-9]+)?}} : index
// R3:       "enzymexla.barrier"
// R3:       "enzymexla.gpu_wrapper"(%c16,
// R3:       loop_seam.candidate = "R k=3 tile 8x2 threads 32"
// GRAPH: remark: loop-seam: {{.*}}host readback of F^t every 4 iterations needs a publication boundary; captured bands cannot expose it

// CUDA-LABEL: llvm.func @periodic_readback
// CUDA:       %[[D2H:.+]] = llvm.mlir.constant(2 : i32)
// CUDA:       llvm.call @cudaLaunchKernel
// CUDA:       llvm.call @cudaMemcpy({{.+}}, %[[D2H]])
// CUDA:       gpu.binary @periodic_readback_kernel
