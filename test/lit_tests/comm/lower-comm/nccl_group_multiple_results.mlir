// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit %s | FileCheck %s

// Recv buffers are aliased by operand position, regardless of which members
// come before them.
func.func @main(%buf: tensor<5xi32>, %peer0: tensor<i32>, %peer1: tensor<i32>) -> (tensor<4xf32>, tensor<5xi32>) {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %results:2 = comm.nccl.group -> tensor<4xf32>, tensor<5xi32> {
    %0 = comm.nccl.recv %peer0, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<4xf32>
    comm.nccl.send %buf, %peer1, %comm : tensor<5xi32>, tensor<i32>, !comm.nccl.comm
    %1 = comm.nccl.recv %peer1, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<5xi32>
    comm.nccl.yield %0, %1 : tensor<4xf32>, tensor<5xi32>
  }
  return %results#0, %results#1 : tensor<4xf32>, tensor<5xi32>
}

// CHECK-DAG: llvm.func @cuMemcpyAsync(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i32
// CHECK-DAG: llvm.func @cuStreamSynchronize(!llvm.ptr) -> i32
// CHECK-DAG: llvm.func @ncclGroupStart() -> i32
// CHECK-DAG: llvm.func @ncclGroupEnd() -> i32
// CHECK-DAG: llvm.func @ncclSend(!llvm.ptr, i64, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-DAG: llvm.func @ncclRecv(!llvm.ptr, i64, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclGroup_Recv_Send_Recv[0.count=4,0.datatype=7,1.count=5,1.datatype=2,2.count=5,2.datatype=2,0.comm=4660,1.comm=4660,2.comm=4660]"
// CHECK: llvm.call @ncclGroupStart()
// CHECK: llvm.call @ncclRecv
// CHECK: llvm.call @ncclSend
// CHECK: llvm.call @ncclRecv
// CHECK: llvm.call @ncclGroupEnd()

// CHECK-LABEL: func.func @main
// CHECK: %[[RESULTS:.*]]:2 = enzymexla.jit_call @"enzymexla_jitwrap_ncclGroup_Recv_Send_Recv[0.count=4,0.datatype=7,1.count=5,1.datatype=2,2.count=5,2.datatype=2,0.comm=4660,1.comm=4660,2.comm=4660]"
// CHECK-SAME: output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 6, operand_tuple_indices = []>]
// CHECK-SAME: -> (tensor<4xf32>, tensor<5xi32>)
// CHECK-NEXT: return %[[RESULTS]]#0, %[[RESULTS]]#1 : tensor<4xf32>, tensor<5xi32>
