// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit -split-input-file %s | FileCheck %s

func.func @dynamic(%buf: tensor<5xi32>, %peer: tensor<i32>, %comm: !comm.nccl.comm) {
  comm.nccl.send %buf, %peer, %comm : tensor<5xi32>, tensor<i32>, !comm.nccl.comm
  return
}

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclSend[count=5,datatype=2]"(
// CHECK: %[[STREAM:.*]] = "enzymexla.get_stream"()
// CHECK-DAG: %[[COUNT:.*]] = llvm.mlir.constant(5 : i64)
// CHECK-DAG: %[[DATATYPE:.*]] = llvm.mlir.constant(2 : i32)
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_PEER:.*]], %arg1, {{.*}}, %[[STREAM]])
// CHECK-NOT: @cuStreamSynchronize
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_COMM:.*]], %arg2, {{.*}}, %[[STREAM]])
// CHECK-NEXT: llvm.call @cuStreamSynchronize(%[[STREAM]])
// CHECK-DAG: %[[PEER:.*]] = llvm.load %[[HOST_PEER]] : !llvm.ptr -> i32
// CHECK-DAG: %[[COMM:.*]] = llvm.load %[[HOST_COMM]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @ncclSend(%arg0, %[[COUNT]], %[[DATATYPE]], %[[PEER]], %[[COMM]], %[[STREAM]]) : (!llvm.ptr, i64, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-LABEL: func.func @dynamic
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclSend[count=5,datatype=2]" (%arg0, %arg1, %arg2) {enzymexla.require_jit_ordering}

// -----

func.func @constant(%buf0: tensor<5xi32>, %buf1: tensor<5xi32>) {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %peer = stablehlo.constant dense<3> : tensor<i32>
  comm.nccl.send %buf0, %peer, %comm : tensor<5xi32>, tensor<i32>, !comm.nccl.comm
  comm.nccl.send %buf1, %peer, %comm : tensor<5xi32>, tensor<i32>, !comm.nccl.comm
  return
}

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclSend[count=5,datatype=2,peer=3,comm=4660]"(
// CHECK-NOT: @cuStreamSynchronize
// CHECK-DAG: %[[PEER:.*]] = llvm.mlir.constant(3 : i32)
// CHECK-DAG: %[[COMM_INT:.*]] = llvm.mlir.constant(4660 : i64)
// CHECK-DAG: %[[COMM:.*]] = llvm.inttoptr %[[COMM_INT]]
// CHECK-NOT: @cuStreamSynchronize
// CHECK: llvm.call @ncclSend(%arg0, {{.*}}, %[[PEER]], %[[COMM]], {{.*}})
// CHECK-LABEL: func.func @constant
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclSend[count=5,datatype=2,peer=3,comm=4660]" (%arg0,
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclSend[count=5,datatype=2,peer=3,comm=4660]" (%arg1,
