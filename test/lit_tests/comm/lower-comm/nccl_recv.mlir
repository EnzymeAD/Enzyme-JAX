// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit %s | FileCheck %s

func.func @main(%peer: tensor<i32>) -> tensor<5xi32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %result = comm.nccl.recv %peer, %comm : (tensor<i32>, !comm.nccl.comm) -> tensor<5xi32>
  return %result : tensor<5xi32>
}

// CHECK-DAG: llvm.func @cuMemcpyAsync(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i32
// CHECK-DAG: llvm.func @cuStreamSynchronize(!llvm.ptr) -> i32
// CHECK-DAG: llvm.func @ncclRecv(!llvm.ptr, i64, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclRecv[count=5,datatype=2,comm=4660]"
// CHECK-SAME: (%[[WRAP_BUF:[^:]*]]: !llvm.ptr{{.*}}, %[[WRAP_PEER:[^:]*]]: !llvm.ptr {llvm.nofree, llvm.readonly}, %{{[^:]*}}: !llvm.ptr {llvm.nofree, llvm.readonly})
// CHECK: %[[STREAM:.*]] = "enzymexla.get_stream"() : () -> !llvm.ptr
// CHECK: %[[COUNT:.*]] = llvm.mlir.constant(5 : i64) : i64
// CHECK: %[[DATATYPE:.*]] = llvm.mlir.constant(2 : i32) : i32
// CHECK: %[[COMM_INT:.*]] = llvm.mlir.constant(4660 : i64) : i64
// CHECK: %[[WRAP_COMM:.*]] = llvm.inttoptr %[[COMM_INT]] : i64 to !llvm.ptr
// CHECK: %[[HOST_PEER:.*]] = llvm.alloca {{.*}} x i32
// CHECK: %[[PEER_BYTES:.*]] = llvm.mlir.constant(4 : i64) : i64
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_PEER]], %[[WRAP_PEER]], %[[PEER_BYTES]], %[[STREAM]])
// CHECK-NEXT: llvm.call @cuStreamSynchronize(%[[STREAM]])
// CHECK: %[[PEER:.*]] = llvm.load %[[HOST_PEER]] : !llvm.ptr -> i32
// CHECK: llvm.call @ncclRecv(%[[WRAP_BUF]], %[[COUNT]], %[[DATATYPE]], %[[PEER]], %[[WRAP_COMM]], %[[STREAM]])
// CHECK: llvm.return
// CHECK-LABEL: func.func @main
// CHECK-SAME: (%[[PEER_ARG:.*]]: tensor<i32>) -> tensor<5xi32> {
// CHECK: %[[COMM:.*]] = stablehlo.constant dense<4660> : tensor<i64>
// CHECK: %[[BUFFER:.*]] = stablehlo.constant dense<0> : tensor<5xi32>
// CHECK: %[[RESULT:.*]] = enzymexla.jit_call @"enzymexla_jitwrap_ncclRecv[count=5,datatype=2,comm=4660]" (%[[BUFFER]], %[[PEER_ARG]], %[[COMM]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> {enzymexla.require_jit_ordering} : (tensor<5xi32>, tensor<i32>, tensor<i64>) -> tensor<5xi32>
// CHECK: return %[[RESULT]] : tensor<5xi32>
// CHECK-NOT: comm.nccl.get_comm_world
