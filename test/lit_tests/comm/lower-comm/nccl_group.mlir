// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit -split-input-file %s | FileCheck %s

func.func @dynamic(%buf: tensor<5xi32>, %dst: tensor<i32>, %src: tensor<i32>, %comm: !comm.nccl.comm) -> tensor<5xi32> {
  %result = comm.nccl.group -> tensor<5xi32> {
    comm.nccl.send %buf, %dst, %comm : tensor<5xi32>, tensor<i32>, !comm.nccl.comm
    %recv = comm.nccl.recv %src, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<5xi32>
    comm.nccl.yield %recv : tensor<5xi32>
  }
  return %result : tensor<5xi32>
}

// The group is a single wrapper. The scalars of all members are synchronized once, before the group starts.

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclGroup_Send_Recv[0.count=5,0.datatype=2,1.count=5,1.datatype=2]"(
// CHECK-DAG: llvm.call @cuMemcpyAsync(%[[HOST_DST:.*]], %arg1,
// CHECK-DAG: llvm.call @cuMemcpyAsync(%[[HOST_SEND_COMM:.*]], %arg2,
// CHECK-NOT: @cuStreamSynchronize
// CHECK-DAG: llvm.call @cuMemcpyAsync(%[[HOST_SRC:.*]], %arg4,
// CHECK-DAG: llvm.call @cuMemcpyAsync(%[[HOST_RECV_COMM:.*]], %arg5,
// CHECK-NEXT: llvm.call @cuStreamSynchronize
// CHECK-NOT: @cuStreamSynchronize
// CHECK-DAG: %[[DST:.*]] = llvm.load %[[HOST_DST]] : !llvm.ptr -> i32
// CHECK-DAG: %[[SEND_COMM:.*]] = llvm.load %[[HOST_SEND_COMM]] : !llvm.ptr -> !llvm.ptr
// CHECK-DAG: %[[SRC:.*]] = llvm.load %[[HOST_SRC]] : !llvm.ptr -> i32
// CHECK-DAG: %[[RECV_COMM:.*]] = llvm.load %[[HOST_RECV_COMM]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @ncclGroupStart()
// CHECK-NEXT: llvm.call @ncclSend(%arg0, {{.*}}, %[[DST]], %[[SEND_COMM]], {{.*}})
// CHECK-NEXT: llvm.call @ncclRecv(%arg3, {{.*}}, %[[SRC]], %[[RECV_COMM]], {{.*}})
// CHECK-NEXT: llvm.call @ncclGroupEnd()
// CHECK-LABEL: func.func @dynamic
// CHECK: %[[RECVBUF:.*]] = stablehlo.constant dense<0> : tensor<5xi32>
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclGroup_Send_Recv[{{.*}}]" (%arg0, %arg1, %arg3, %[[RECVBUF]], %arg2, %arg3) <{{.*}}operand_index = 3,{{.*}}> {enzymexla.require_jit_ordering}

// -----

func.func @constant(%buf: tensor<5xi32>) -> tensor<5xi32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %dst = stablehlo.constant dense<3> : tensor<i32>
  %src = stablehlo.constant dense<4> : tensor<i32>
  %result = comm.nccl.group -> tensor<5xi32> {
    comm.nccl.send %buf, %dst, %comm : tensor<5xi32>, tensor<i32>, !comm.nccl.comm
    %recv = comm.nccl.recv %src, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<5xi32>
    comm.nccl.yield %recv : tensor<5xi32>
  }
  return %result : tensor<5xi32>
}

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclGroup_Send_Recv[0.count=5,0.datatype=2,1.count=5,1.datatype=2,0.peer=3,0.comm=4660,1.peer=4,1.comm=4660]"(
// CHECK-NOT: @cuStreamSynchronize
// CHECK-DAG: %[[DST:.*]] = llvm.mlir.constant(3 : i32)
// CHECK-DAG: %[[SRC:.*]] = llvm.mlir.constant(4 : i32)
// CHECK-NOT: @cuStreamSynchronize
// CHECK: llvm.call @ncclGroupStart()
// CHECK-NEXT: llvm.call @ncclSend(%arg0, {{.*}}, %[[DST]], {{.*}})
// CHECK-NEXT: llvm.call @ncclRecv(%arg3, {{.*}}, %[[SRC]], {{.*}})

// -----

func.func @multiple_results(%buf: tensor<5xi32>, %peer0: tensor<i32>, %peer1: tensor<i32>) -> (tensor<4xf32>, tensor<5xi32>) {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %results:2 = comm.nccl.group -> tensor<4xf32>, tensor<5xi32> {
    %0 = comm.nccl.recv %peer0, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<4xf32>
    comm.nccl.send %buf, %peer1, %comm : tensor<5xi32>, tensor<i32>, !comm.nccl.comm
    %1 = comm.nccl.recv %peer1, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<5xi32>
    comm.nccl.yield %0, %1 : tensor<4xf32>, tensor<5xi32>
  }
  return %results#0, %results#1 : tensor<4xf32>, tensor<5xi32>
}

// CHECK-LABEL: func.func @multiple_results
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclGroup_Recv_Send_Recv[0.count=4,0.datatype=7,1.count=5,1.datatype=2,2.count=5,2.datatype=2,{{.*}}]" {{.*}}output_tuple_indices = [0], operand_index = 0,{{.*}}output_tuple_indices = [1], operand_index = 6,{{.*}} -> (tensor<4xf32>, tensor<5xi32>)
