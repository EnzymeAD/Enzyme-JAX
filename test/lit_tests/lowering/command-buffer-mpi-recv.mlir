// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(map-symbol{symbols=Reactant_NCCL_COMM_WORLD=0x1234},lower-enzymexla-mpi{backend=cpu},lower-comm-to-jit,mark-jit-call-command-buffer-compatible)" | FileCheck %s --implicit-check-not=command_buffer_compatible

// A receive must run on every execution, so it can not be replayed from a
// command buffer.

module attributes {gpu.container_module} {
  gpu.module @kernels {
    gpu.func @kern(%arg0: !llvm.ptr) kernel {
      gpu.return
    }
  }

  func.func @mpi_recv(%arg0: tensor<5xf64>, %count: tensor<i32>, %source: tensor<i32>, %tag: tensor<i32>) -> tensor<5xf64> {
    %0 = enzymexla.mpi.recv(%arg0, %count, %source, %tag) <{datatype = #enzymexla.datatype<MPI_DOUBLE>}> : (tensor<5xf64>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<5xf64>
    return %0 : tensor<5xf64>
  }

  func.func @nccl_recv(%peer: tensor<i32>) -> tensor<5xi32> {
    %comm = comm.nccl.get_comm_world : !comm.nccl.comm
    %0 = comm.nccl.recv %peer, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<5xi32>
    return %0 : tensor<5xi32>
  }

  // The launch and the call are compatible, only the receive is not.
  llvm.func @MPI_Recv(!llvm.ptr, i32, !llvm.ptr, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
  func.func private @recv_then_launch(%arg0: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %0 = llvm.call @MPI_Recv(%arg0, %c0_i32, %null, %c0_i32, %c0_i32, %null, %null) : (!llvm.ptr, i32, !llvm.ptr, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
    %stream = "enzymexla.get_stream"() : () -> !gpu.async.token
    %1 = gpu.launch_func async [%stream] @kernels::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) : i64 args(%arg0 : !llvm.ptr)
    return
  }
  func.func @side_effect_free_recv(%arg0: tensor<5xf64>) {
    enzymexla.jit_call @recv_then_launch (%arg0) <{xla_side_effect_free}> : (tensor<5xf64>) -> ()
    return
  }
}

// CHECK-LABEL: func.func @mpi_recv(
// CHECK:         enzymexla.jit_call @enzymexla_wrapper_MPI_Recv_MPI_DOUBLE
// CHECK-LABEL: func.func @nccl_recv(
// CHECK:         enzymexla.jit_call @"enzymexla_jitwrap_ncclRecv[count=5,datatype=2,comm=4660]"
// CHECK-LABEL: func.func @side_effect_free_recv(
// CHECK:         enzymexla.jit_call @recv_then_launch
