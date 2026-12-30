// RUN: enzymexlamlir-opt --map-symbol="symbols=Reactant_NCCL_COMM_WORLD=0x1234" --lower-comm-to-jit %s | FileCheck %s

func.func @main(%buf: tensor<5xf32>, %root: tensor<i32>) -> tensor<5xf32> {
  %comm = comm.nccl.get_comm_world : !comm.nccl.comm
  %result = comm.nccl.reduce %buf, #comm.nccl.red_op<ncclMax>, %root, %comm : tensor<5xf32>
  return %result : tensor<5xf32>
}

// CHECK-DAG: llvm.func @cuMemcpyAsync(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i32
// CHECK-DAG: llvm.func @cuStreamSynchronize(!llvm.ptr) -> i32
// CHECK-DAG: llvm.func @ncclReduce(!llvm.ptr, !llvm.ptr, i64, i32, i32, i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-LABEL: llvm.func private @enzymexla_jitwrap_ncclReduce
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_REDOP:.*]], %arg4, {{.*}})
// CHECK: llvm.call @cuMemcpyAsync(%[[HOST_ROOT:.*]], %arg5, {{.*}})
// CHECK: %[[REDOP:.*]] = llvm.load %[[HOST_REDOP]] : !llvm.ptr -> i32
// CHECK: %[[ROOT:.*]] = llvm.load %[[HOST_ROOT]] : !llvm.ptr -> i32
// CHECK: llvm.call @ncclReduce(%arg0, %arg1, {{.*}}, %[[REDOP]], %[[ROOT]], {{.*}})

// CHECK-LABEL: func.func @main
// CHECK-SAME: (%[[BUF:.*]]: tensor<5xf32>, %[[ROOT:.*]]: tensor<i32>)
// CHECK: %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<5xf32>
// CHECK: %[[REDOP:.*]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK: enzymexla.jit_call @enzymexla_jitwrap_ncclReduce (%[[BUF]], %[[ZEROS]], {{.*}}, %[[REDOP]], %[[ROOT]], {{.*}}) <{{.*}}operand_index = 1,{{.*}}>
