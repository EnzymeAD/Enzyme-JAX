// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(gpu-launch-recognition{backend=cpu})" | FileCheck %s --check-prefix=CHECK-CPU --implicit-check-not="llvm.call @cuda" --implicit-check-not="llvm.invoke @cuda"
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(gpu-launch-recognition{backend=cuda})" | FileCheck %s --check-prefix=CHECK-CUDA

// On the CPU backend, synchronous CUDA error and sync calls (both `llvm.call`
// and `llvm.invoke`, across integer, non-integer, and void results) are folded
// to zero/success; on the CUDA backend they are preserved.
module {
  llvm.func @cudaGetLastError() -> i32
  llvm.func @cudaPeekAtLastError() -> !llvm.ptr
  llvm.func @cudaDeviceSynchronize()
  llvm.func @cudaThreadSynchronize() -> i32
  llvm.func @__gxx_personality_v0(...) -> i32

  llvm.func @test_calls() -> i32 {
    %e0 = llvm.call @cudaGetLastError() : () -> i32
    %p = llvm.call @cudaPeekAtLastError() : () -> !llvm.ptr
    llvm.call @cudaDeviceSynchronize() : () -> ()
    %e1 = llvm.call @cudaThreadSynchronize() : () -> i32
    %pi = llvm.ptrtoint %p : !llvm.ptr to i32
    %sum0 = llvm.add %e0, %e1 : i32
    %sum1 = llvm.add %sum0, %pi : i32
    llvm.return %sum1 : i32
  }

  llvm.func @test_invokes() -> i32 attributes {personality = @__gxx_personality_v0} {
    %e0 = llvm.invoke @cudaGetLastError() to ^ok0 unwind ^lp : () -> i32
  ^ok0:
    %p = llvm.invoke @cudaPeekAtLastError() to ^ok1 unwind ^lp : () -> !llvm.ptr
  ^ok1:
    llvm.invoke @cudaDeviceSynchronize() to ^ok2 unwind ^lp : () -> ()
  ^ok2:
    %e1 = llvm.invoke @cudaThreadSynchronize() to ^ok3 unwind ^lp : () -> i32
  ^ok3:
    %pi = llvm.ptrtoint %p : !llvm.ptr to i32
    %sum0 = llvm.add %e0, %e1 : i32
    %sum1 = llvm.add %sum0, %pi : i32
    llvm.return %sum1 : i32
  ^lp:
    %lp = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
    %one = llvm.mlir.constant(1 : i32) : i32
    llvm.return %one : i32
  }
}

// CHECK-CPU-LABEL: llvm.func @test_calls() -> i32 {
// CHECK-CPU: %[[Z0:.+]] = llvm.mlir.zero : i32
// CHECK-CPU: %[[ZP:.+]] = llvm.mlir.zero : !llvm.ptr
// CHECK-CPU: %[[Z1:.+]] = llvm.mlir.zero : i32
// CHECK-CPU: %[[PI:.+]] = llvm.ptrtoint %[[ZP]] : !llvm.ptr to i32
// CHECK-CPU: %[[S0:.+]] = llvm.add %[[Z0]], %[[Z1]] : i32
// CHECK-CPU: %[[S1:.+]] = llvm.add %[[S0]], %[[PI]] : i32
// CHECK-CPU: llvm.return %[[S1]] : i32
// CHECK-CPU: }

// CHECK-CPU-LABEL: llvm.func @test_invokes() -> i32
// CHECK-CPU: %[[IZ0:.+]] = llvm.mlir.zero : i32
// CHECK-CPU: llvm.br ^[[OK0:.+]]{{$}}
// CHECK-CPU: ^[[OK0]]:
// CHECK-CPU: %[[IZP:.+]] = llvm.mlir.zero : !llvm.ptr
// CHECK-CPU: llvm.br ^[[OK1:.+]]{{$}}
// CHECK-CPU: ^[[OK1]]:
// CHECK-CPU: llvm.br ^[[OK2:.+]]{{$}}
// CHECK-CPU: ^[[OK2]]:
// CHECK-CPU: %[[IZ1:.+]] = llvm.mlir.zero : i32
// CHECK-CPU: llvm.br ^[[OK3:.+]]{{$}}
// CHECK-CPU: ^[[OK3]]:
// CHECK-CPU: %[[IPI:.+]] = llvm.ptrtoint %[[IZP]] : !llvm.ptr to i32
// CHECK-CPU: %[[IS0:.+]] = llvm.add %[[IZ0]], %[[IZ1]] : i32
// CHECK-CPU: %[[IS1:.+]] = llvm.add %[[IS0]], %[[IPI]] : i32
// CHECK-CPU: llvm.return %[[IS1]] : i32
// CHECK-CPU: }

// CHECK-CUDA-LABEL: llvm.func @test_calls() -> i32 {
// CHECK-CUDA: llvm.call @cudaGetLastError() : () -> i32
// CHECK-CUDA: llvm.call @cudaPeekAtLastError() : () -> !llvm.ptr
// CHECK-CUDA: llvm.call @cudaDeviceSynchronize() : () -> ()
// CHECK-CUDA: llvm.call @cudaThreadSynchronize() : () -> i32
// CHECK-CUDA: }

// CHECK-CUDA-LABEL: llvm.func @test_invokes() -> i32
// CHECK-CUDA: llvm.invoke @cudaGetLastError() to ^{{.+}} unwind ^{{.+}} : () -> i32
// CHECK-CUDA: llvm.invoke @cudaPeekAtLastError() to ^{{.+}} unwind ^{{.+}} : () -> !llvm.ptr
// CHECK-CUDA: llvm.invoke @cudaDeviceSynchronize() to ^{{.+}} unwind ^{{.+}} : () -> ()
// CHECK-CUDA: llvm.invoke @cudaThreadSynchronize() to ^{{.+}} unwind ^{{.+}} : () -> i32
// CHECK-CUDA: }
