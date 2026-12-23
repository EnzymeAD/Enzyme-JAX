// RUN: enzymexlamlir-opt %s | FileCheck %s

// CHECK: func.func @main(%[[BUF:.*]]: tensor<4xf32>, %[[ROOT:.*]]: tensor<i32>, %[[COMM:.*]]: !comm.nccl.comm) -> tensor<4xf32> {
func.func @main(%buf : tensor<4xf32>, %root : tensor<i32>, %comm : !comm.nccl.comm) -> tensor<4xf32> {
    // CHECK-NEXT: %[[v0:.*]] = comm.nccl.reduce %[[BUF]], <ncclSum>, %[[ROOT]], %[[COMM]] : tensor<4xf32>
    %0 = comm.nccl.reduce %buf, #comm.nccl.red_op<ncclSum>, %root, %comm : tensor<4xf32>
    return %0 : tensor<4xf32>
}
