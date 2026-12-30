// RUN: enzymexlamlir-opt %s -split-input-file -verify-diagnostics | FileCheck %s


// CHECK: func.func @main(%[[REQ:.*]]: !comm.mpi.requested<tensor<4xf32>>) -> tensor<4xf32> {
func.func @main(%req : !comm.mpi.requested<tensor<4xf32>>) -> tensor<4xf32> {
    // CHECK-NEXT: %[[v0:.*]] = comm.mpi.wait %[[REQ]] : !comm.mpi.requested<tensor<4xf32>>
    %0 = comm.mpi.wait %req : !comm.mpi.requested<tensor<4xf32>>
    return %0 : tensor<4xf32>
}

// -----

func.func @mismatched_buffer(%req : !comm.mpi.requested<tensor<4xf32>>) -> tensor<8xf32> {
    // expected-error @+1 {{failed to verify that result is the buffer held by the request}}
    %0 = "comm.mpi.wait"(%req) : (!comm.mpi.requested<tensor<4xf32>>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
}
