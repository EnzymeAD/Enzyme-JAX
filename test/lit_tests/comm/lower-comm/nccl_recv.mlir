// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit -split-input-file %s | FileCheck %s

func.func @dynamic(%peer: tensor<i32>, %comm: !comm.nccl.comm) -> tensor<5xi32> {
  %result = comm.nccl.recv %peer, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<5xi32>
  return %result : tensor<5xi32>
}

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclRecv[count=5,datatype=2]"(%arg0: !llvm.ptr {llvm.nofree, llvm.writeonly}
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_PEER:.*]], %arg1,
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_COMM:.*]], %arg2,
// CHECK-DAG: %[[PEER:.*]] = llvm.load %[[HOST_PEER]] : !llvm.ptr -> i32
// CHECK-DAG: %[[COMM:.*]] = llvm.load %[[HOST_COMM]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @ncclRecv(%arg0, {{.*}}, %[[PEER]], %[[COMM]], {{.*}}) : (!llvm.ptr, i64, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-LABEL: func.func @dynamic
// CHECK: %[[BUFFER:.*]] = stablehlo.constant dense<0> : tensor<5xi32>
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclRecv[count=5,datatype=2]" (%[[BUFFER]], %arg0, %arg1) <{{.*}}operand_index = 0,{{.*}}> {enzymexla.require_jit_ordering}

// -----

func.func @constant() -> tensor<5xi32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %peer = stablehlo.constant dense<3> : tensor<i32>
  %result = comm.nccl.recv %peer, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<5xi32>
  return %result : tensor<5xi32>
}

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclRecv[count=5,datatype=2,peer=3,comm=4660]"(
// CHECK-NOT: @cuStreamSynchronize
// CHECK-DAG: %[[PEER:.*]] = llvm.mlir.constant(3 : i32)
// CHECK-DAG: %[[COMM:.*]] = llvm.inttoptr
// CHECK-NOT: @cuStreamSynchronize
// CHECK: llvm.call @ncclRecv(%arg0, {{.*}}, %[[PEER]], %[[COMM]], {{.*}})
