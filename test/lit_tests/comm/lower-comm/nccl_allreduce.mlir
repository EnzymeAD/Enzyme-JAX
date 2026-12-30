// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT
// RUN: not enzymexlamlir-opt --map-symbol="symbols=UNRELATED=0x1" --lower-comm-to-jit %s 2>&1 | FileCheck %s --check-prefix=NO-COMM
// RUN: not enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x0" --lower-comm-to-jit %s 2>&1 | FileCheck %s --check-prefix=NULL-COMM

func.func @main(%buf: tensor<5xi32>) -> tensor<5xi32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %result = comm.nccl.allreduce %buf, #comm.nccl.red_op<ncclSum>, %comm : (tensor<5xi32>, !comm.nccl.comm) -> tensor<5xi32>
  return %result : tensor<5xi32>
}

// JIT-DAG: llvm.func @cuMemcpyAsync(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i32
// JIT-DAG: llvm.func @cuStreamSynchronize(!llvm.ptr) -> i32
// JIT-DAG: llvm.func @ncclAllReduce(!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// JIT-LABEL: llvm.func private @enzymexla_jitwrap_ncclAllReduce
// JIT-SAME: (%[[WRAP_BUF:[^:]*]]: !llvm.ptr
// JIT: %[[STREAM:.*]] = "enzymexla.get_stream"() : () -> !llvm.ptr
// JIT: %[[HOST_COUNT:.*]] = llvm.alloca
// JIT: %[[HOST_DATATYPE:.*]] = llvm.alloca
// JIT: %[[HOST_REDOP:.*]] = llvm.alloca
// JIT: %[[HOST_COMM:.*]] = llvm.alloca
// JIT: %[[COUNT_BYTES:.*]] = llvm.mlir.constant(8 : i64) : i64
// JIT: llvm.call @cuMemcpyAsync(%[[HOST_COUNT]], {{.*}}, %[[COUNT_BYTES]], %[[STREAM]])
// JIT: %[[DATATYPE_BYTES:.*]] = llvm.mlir.constant(4 : i64) : i64
// JIT: llvm.call @cuMemcpyAsync(%[[HOST_DATATYPE]], {{.*}}, %[[DATATYPE_BYTES]], %[[STREAM]])
// JIT: %[[REDOP_BYTES:.*]] = llvm.mlir.constant(4 : i64) : i64
// JIT: llvm.call @cuMemcpyAsync(%[[HOST_REDOP]], {{.*}}, %[[REDOP_BYTES]], %[[STREAM]])
// JIT: %[[COMM_BYTES:.*]] = llvm.mlir.constant(8 : i64) : i64
// JIT: llvm.call @cuMemcpyAsync(%[[HOST_COMM]], {{.*}}, %[[COMM_BYTES]], %[[STREAM]])
// JIT: llvm.call @cuStreamSynchronize(%[[STREAM]])
// JIT: %[[COUNT:.*]] = llvm.load %[[HOST_COUNT]] : !llvm.ptr -> i64
// JIT: %[[DATATYPE:.*]] = llvm.load %[[HOST_DATATYPE]] : !llvm.ptr -> i32
// JIT: %[[REDOP:.*]] = llvm.load %[[HOST_REDOP]] : !llvm.ptr -> i32
// JIT: %[[WRAP_COMM:.*]] = llvm.load %[[HOST_COMM]] : !llvm.ptr -> !llvm.ptr
// JIT: llvm.call @ncclAllReduce(%[[WRAP_BUF]], %[[WRAP_BUF]], %[[COUNT]], %[[DATATYPE]], %[[REDOP]], %[[WRAP_COMM]], %[[STREAM]])
// JIT: llvm.return
// JIT-LABEL: func.func @main
// JIT-SAME: (%[[BUF:.*]]: tensor<5xi32>) -> tensor<5xi32> {
// JIT: %[[COMM:.*]] = stablehlo.constant dense<4660> : tensor<i64>
// JIT: stablehlo.constant dense<5> : tensor<i64>
// JIT: enzymexla.jit_call @enzymexla_jitwrap_ncclAllReduce ({{.*}}%[[COMM]]) {{.*}}{enzymexla.require_jit_ordering}
// JIT-NOT: comm.nccl.get_comm_world

// NO-COMM: 'comm.nccl.get_comm_world' op requires a registered NCCL communicator: Symbol not found: Reactant_NCCL_COMM_WORLD
// NULL-COMM: 'comm.nccl.get_comm_world' op registered NCCL communicator is null
