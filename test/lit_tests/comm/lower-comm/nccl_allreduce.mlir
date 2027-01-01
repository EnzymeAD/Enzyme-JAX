// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit -split-input-file %s | FileCheck %s --check-prefix=JIT
// RUN: not enzymexlamlir-opt --map-symbol="symbols=UNRELATED=0x1" --lower-comm-to-jit -split-input-file %s 2>&1 | FileCheck %s --check-prefix=NO-COMM
// RUN: not enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x0" --lower-comm-to-jit -split-input-file %s 2>&1 | FileCheck %s --check-prefix=NULL-COMM

func.func @constant(%buf: tensor<5xi32>) -> tensor<5xi32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %result = comm.nccl.allreduce %buf, #comm.nccl.red_op<ncclSum>, %comm : (tensor<5xi32>, !comm.nccl.comm) -> tensor<5xi32>
  return %result : tensor<5xi32>
}

// All scalars are constant, so nothing is copied or synchronized.
// JIT-LABEL: llvm.func private @"enzymexla_jitwrap_ncclAllReduce[count=5,datatype=2,redop=0,comm=4660]"(
// JIT: %[[STREAM:.*]] = "enzymexla.get_stream"()
// JIT-NOT: @cuStreamSynchronize
// JIT-DAG: %[[COUNT:.*]] = llvm.mlir.constant(5 : i64)
// JIT-DAG: %[[DATATYPE:.*]] = llvm.mlir.constant(2 : i32)
// JIT-DAG: %[[REDOP:.*]] = llvm.mlir.constant(0 : i32)
// JIT-DAG: %[[COMM:.*]] = llvm.inttoptr
// JIT-NOT: @cuStreamSynchronize
// JIT: llvm.call @ncclAllReduce(%arg0, %arg0, %[[COUNT]], %[[DATATYPE]], %[[REDOP]], %[[COMM]], %[[STREAM]]) : (!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// JIT-LABEL: func.func @constant
// JIT: %[[COMM:.*]] = stablehlo.constant dense<4660> : tensor<i64>
// JIT: enzymexla.jit_call @"enzymexla_jitwrap_ncclAllReduce[count=5,datatype=2,redop=0,comm=4660]" (%arg0, %[[COMM]]) <{{.*}}operand_index = 0,{{.*}}> {enzymexla.require_jit_ordering}

// NO-COMM: 'comm.nccl.get_comm_world' op requires a registered NCCL communicator: Symbol not found: Reactant_NCCL_COMM_WORLD
// NULL-COMM: 'comm.nccl.get_comm_world' op registered NCCL communicator is null

// -----

func.func @dynamic(%buf: tensor<5xi32>, %comm: !comm.nccl.comm) -> tensor<5xi32> {
  %result = comm.nccl.allreduce %buf, #comm.nccl.red_op<ncclSum>, %comm : (tensor<5xi32>, !comm.nccl.comm) -> tensor<5xi32>
  return %result : tensor<5xi32>
}

// JIT-LABEL: llvm.func private @"enzymexla_jitwrap_ncclAllReduce[count=5,datatype=2,redop=0]"(
// JIT: llvm.call @cuMemcpyAsync(%[[HOST_COMM:.*]], %arg1,
// JIT-NEXT: llvm.call @cuStreamSynchronize
// JIT: %[[COMM:.*]] = llvm.load %[[HOST_COMM]] : !llvm.ptr -> !llvm.ptr
// JIT: llvm.call @ncclAllReduce(%arg0, %arg0, {{.*}}, %[[COMM]], {{.*}})
