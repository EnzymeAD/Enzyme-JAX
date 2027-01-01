// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit -split-input-file %s | FileCheck %s

func.func @constant() -> tensor<i32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %rank = comm.nccl.comm_user_rank %comm : tensor<i32>
  return %rank : tensor<i32>
}

// CHECK-LABEL: llvm.func private @"enzymexla_jitwrap_ncclCommUserRank[comm=4660]"(
// CHECK-NOT: @cuStreamSynchronize
// CHECK: %[[COMM:.*]] = llvm.inttoptr
// CHECK-NOT: @cuStreamSynchronize
// CHECK: llvm.call @ncclCommUserRank(%[[COMM]], %[[HOST_RESULT:.*]]) : (!llvm.ptr, !llvm.ptr) -> i32
// CHECK: llvm.call @cuMemcpyAsync(%arg1, %[[HOST_RESULT]],
// CHECK-LABEL: func.func @constant
// CHECK: %[[RESULT:.*]] = stablehlo.constant dense<-1> : tensor<i32>
// CHECK: enzymexla.jit_call @"enzymexla_jitwrap_ncclCommUserRank[comm=4660]" ({{.*}}, %[[RESULT]]) <{{.*}}operand_index = 1,{{.*}}xla_side_effect_free>

// -----

func.func @dynamic(%comm: !comm.nccl.comm) -> tensor<i32> {
  %result = comm.nccl.comm_user_rank %comm : tensor<i32>
  return %result : tensor<i32>
}

// CHECK-LABEL: llvm.func private @enzymexla_jitwrap_ncclCommUserRank(
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_COMM:.*]], %arg0,
// CHECK-NEXT: llvm.call @cuStreamSynchronize
// CHECK: %[[COMM:.*]] = llvm.load %[[HOST_COMM]] : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.call @ncclCommUserRank(%[[COMM]], {{.*}})
