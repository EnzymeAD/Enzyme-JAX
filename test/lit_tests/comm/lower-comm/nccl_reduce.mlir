// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit -split-input-file %s | FileCheck %s

func.func @dynamic(%buf: tensor<5xf32>, %root: tensor<i32>, %comm: !comm.nccl.comm) -> tensor<5xf32> {
  %result = comm.nccl.reduce %buf, #comm.nccl.red_op<ncclMax>, %root, %comm : tensor<5xf32>
  return %result : tensor<5xf32>
}

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclReduce[count=5,datatype=7,redop=2]"(
// CHECK: %[[REDOP:.*]] = llvm.mlir.constant(2 : i32)
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_ROOT:.*]], %arg2,
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_COMM:.*]], %arg3,
// CHECK-DAG: %[[ROOT:.*]] = llvm.load %[[HOST_ROOT]] : !llvm.ptr -> i32
// CHECK-DAG: %[[COMM:.*]] = llvm.load %[[HOST_COMM]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @ncclReduce(%arg0, %arg1, {{.*}}, %[[REDOP]], %[[ROOT]], %[[COMM]], {{.*}}) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-LABEL: func.func @dynamic
// CHECK: %[[RECVBUF:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<5xf32>
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclReduce[count=5,datatype=7,redop=2]" (%arg0, %[[RECVBUF]], %arg1, %arg2) <{{.*}}operand_index = 1,{{.*}}> {enzymexla.require_jit_ordering}

// -----

func.func @constant(%buf: tensor<5xf32>) -> tensor<5xf32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %root = stablehlo.constant dense<3> : tensor<i32>
  %result = comm.nccl.reduce %buf, #comm.nccl.red_op<ncclMax>, %root, %comm : tensor<5xf32>
  return %result : tensor<5xf32>
}

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclReduce[count=5,datatype=7,redop=2,root=3,comm=4660]"(
// CHECK-NOT: @cuStreamSynchronize
// CHECK-DAG: %[[ROOT:.*]] = llvm.mlir.constant(3 : i32)
// CHECK-DAG: %[[COMM:.*]] = llvm.inttoptr
// CHECK-NOT: @cuStreamSynchronize
// CHECK: llvm.call @ncclReduce(%arg0, %arg1, {{.*}}, %[[ROOT]], %[[COMM]], {{.*}})
