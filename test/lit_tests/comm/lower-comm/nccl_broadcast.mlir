// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit %s | FileCheck %s

func.func @main(%buf: tensor<5xf32>, %root: tensor<i32>) -> tensor<5xf32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %result = comm.nccl.broadcast %buf, %root, %comm : (tensor<5xf32>, tensor<i32>, !comm.nccl.comm) -> tensor<5xf32>
  return %result : tensor<5xf32>
}

// CHECK-DAG: llvm.func @cuMemcpyAsync(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i32
// CHECK-DAG: llvm.func @cuStreamSynchronize(!llvm.ptr) -> i32
// CHECK-DAG: llvm.func @ncclBroadcast(!llvm.ptr, !llvm.ptr, i64, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclBroadcast[count=5,datatype=7,comm=4660]"
// CHECK-SAME: (%[[WRAP_BUF:[^:]*]]: !llvm.ptr{{.*}}, %[[WRAP_ROOT:[^:]*]]: !llvm.ptr {llvm.nofree, llvm.readonly}, %{{[^:]*}}: !llvm.ptr {llvm.nofree, llvm.readonly})
// CHECK-SAME: attributes {enzymexla.comm}
// CHECK: %[[STREAM:.*]] = "enzymexla.get_stream"() : () -> !llvm.ptr
// CHECK: %[[COUNT:.*]] = llvm.mlir.constant(5 : i64) : i64
// CHECK: %[[DATATYPE:.*]] = llvm.mlir.constant(7 : i32) : i32
// CHECK: %[[COMM_INT:.*]] = llvm.mlir.constant(4660 : i64) : i64
// CHECK: %[[WRAP_COMM:.*]] = llvm.inttoptr %[[COMM_INT]] : i64 to !llvm.ptr
// CHECK: %[[HOST_ROOT:.*]] = llvm.alloca {{.*}} x i32
// CHECK: %[[ROOT_BYTES:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_ROOT]], %[[WRAP_ROOT]], %[[ROOT_BYTES]], %[[STREAM]])
// CHECK-NEXT: llvm.call @cuStreamSynchronize(%[[STREAM]])
// CHECK: %[[ROOT:.*]] = llvm.load %[[HOST_ROOT]] : !llvm.ptr -> i32
// CHECK: llvm.call @ncclBroadcast(%[[WRAP_BUF]], %[[WRAP_BUF]], %[[COUNT]], %[[DATATYPE]], %[[ROOT]], %[[WRAP_COMM]], %[[STREAM]])
// CHECK: llvm.return
// CHECK-LABEL: func.func @main
// CHECK-SAME: (%[[BUF:.*]]: tensor<5xf32>, %[[ROOT_ARG:.*]]: tensor<i32>) -> tensor<5xf32> {
// CHECK: %[[COMM:.*]] = stablehlo.constant dense<4660> : tensor<i64>
// CHECK: %[[RESULT:.*]] = enzymexla.jit_call @"enzymexla_jitwrap_ncclBroadcast[count=5,datatype=7,comm=4660]" (%[[BUF]], %[[ROOT_ARG]], %[[COMM]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<5xf32>, tensor<i32>, tensor<i64>) -> tensor<5xf32>
// CHECK: return %[[RESULT]] : tensor<5xf32>
// CHECK-NOT: comm.nccl
