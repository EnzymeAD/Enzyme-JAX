// RUN: enzymexlamlir-opt --lower-comm-to-stablehlo %s | FileCheck %s --check-prefix=SHLO
// RUN: enzymexlamlir-opt --lower-comm-to-jit %s | FileCheck %s --check-prefix=JIT

func.func @main(%req : !comm.mpi.requested<tensor<4xf32>>) -> !comm.mpi.requested<tensor<4xf32>> {
    return %req : !comm.mpi.requested<tensor<4xf32>>
}

// SHLO-LABEL: func.func @requested
// SHLO-SAME: (%[[BUF:.*]]: tensor<4xf32>, %[[REQ:.*]]: tensor<i64>) -> (tensor<4xf32>, tensor<i64>) {
// SHLO-NEXT: return %[[BUF]], %[[REQ]] : tensor<4xf32>, tensor<i64>

// JIT-LABEL: func.func @requested
// JIT-SAME: (%[[BUF:.*]]: tensor<4xf32>, %[[REQ:.*]]: tensor<i64>) -> (tensor<4xf32>, tensor<i64>) {
// JIT-NEXT: return %[[BUF]], %[[REQ]] : tensor<4xf32>, tensor<i64>
