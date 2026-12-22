// RUN: enzymexlamlir-opt %s -split-input-file -verify-diagnostics | FileCheck %s


// CHECK: func.func @main(%[[BUF:.*]]: tensor<4xf32>, %[[TAG:.*]]: tensor<i32>, %[[DEST:.*]]: tensor<i32>, %[[COMM:.*]]: !comm.mpi.comm) -> !comm.mpi.requested<tensor<4xf32>> {
func.func @main(%buf : tensor<4xf32>, %tag : tensor<i32>, %dest : tensor<i32>, %comm : !comm.mpi.comm) -> !comm.mpi.requested<tensor<4xf32>> {
    // CHECK-NEXT: %[[REQ:.*]] = comm.mpi.isend %[[BUF]], %[[TAG]], %[[DEST]], %[[COMM]] : (tensor<4xf32>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> !comm.mpi.requested<tensor<4xf32>>
    %0 = comm.mpi.isend %buf, %tag, %dest, %comm : (tensor<4xf32>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> !comm.mpi.requested<tensor<4xf32>>
    return %0 : !comm.mpi.requested<tensor<4xf32>>
}

// -----

func.func @mismatched_buffer(%buf : tensor<4xf32>, %tag : tensor<i32>, %dest : tensor<i32>, %comm : !comm.mpi.comm) -> !comm.mpi.requested<tensor<8xf32>> {
    // expected-error @+1 {{failed to verify that result holds the type of the sent buffer}}
    %0 = comm.mpi.isend %buf, %tag, %dest, %comm : (tensor<4xf32>, tensor<i32>, tensor<i32>, !comm.mpi.comm) -> !comm.mpi.requested<tensor<8xf32>>
    return %0 : !comm.mpi.requested<tensor<8xf32>>
}
